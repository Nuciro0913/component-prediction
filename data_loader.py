"""
data_loader.py
日本食品標準成分表2020年版（八訂）増補2023年 のExcelデータを
文部科学省のサイトからDLしてパース・検索するモジュール
"""

from __future__ import annotations

import re
import io
import os
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# ダウンロードURL（2020年版（八訂）第2章データ - 一般成分・無機質・ビタミン）
# ──────────────────────────────────────────────────────────────
MEXT_EXCEL_URL = (
    "https://www.mext.go.jp/content/20201225-mxt_kagsei-mext_01110_012.xlsx"
)
# 正誤表適用後データ（フォールバック）
MEXT_EXCEL_URL_2020 = (
    "https://www.mext.go.jp/content/20201225-mxt_kagsei-mext_01110_101.xlsx"
)

CACHE_DIR = Path(__file__).parent / "data"
CACHE_FILE = CACHE_DIR / "food_composition.parquet"
EXCEL_CACHE = CACHE_DIR / "food_composition.xlsx"

# ──────────────────────────────────────────────────────────────
# 栄養素の列名マッピング（成分表のExcel → 内部キー）
# ──────────────────────────────────────────────────────────────
# 対応する栄養素（製品ラベルで一般的に記載されるもの）
NUTRIENT_COLS = {
    "energy_kcal": "エネルギー(kcal)",
    "protein":     "たんぱく質",
    "fat":         "脂質",
    "carb":        "炭水化物",
    "fiber":       "食物繊維総量",
    "sugar":       "糖質",
    "salt":        "食塩相当量",
    "sodium":      "ナトリウム",
    "calcium":     "カルシウム",
    "iron":        "鉄",
    "vitamin_c":   "ビタミンC",
}

# ──────────────────────────────────────────────────────────────
# ダウンロード & キャッシュ
# ──────────────────────────────────────────────────────────────

def _download_excel(url: str, dest: Path) -> bool:
    """URLからExcelをダウンロードしてdestに保存（成功ならTrue）"""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; FoodDBLoader/1.0)"}
    try:
        resp = requests.get(url, headers=headers, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        return True
    except Exception as e:
        logger.warning("Download failed from %s: %s", url, e)
        return False


def _ensure_excel() -> Path:
    """Excelキャッシュがなければダウンロードする"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if EXCEL_CACHE.exists():
        return EXCEL_CACHE
    # 増補2023年版を試みてから、2020年版にフォールバック
    for url in [MEXT_EXCEL_URL, MEXT_EXCEL_URL_2020]:
        if _download_excel(url, EXCEL_CACHE):
            logger.info("Downloaded food composition table from %s", url)
            return EXCEL_CACHE
    raise RuntimeError(
        "日本食品標準成分表のExcelをダウンロードできませんでした。\n"
        "ネットワーク接続を確認するか、手動でExcelを "
        f"{EXCEL_CACHE} に配置してください。"
    )


# ──────────────────────────────────────────────────────────────
# Excelパース
# ──────────────────────────────────────────────────────────────

def _find_header_row(sheet: pd.DataFrame, keyword: str = "食品名") -> int:
    """ヘッダー行のインデックスを探す"""
    for i, row in sheet.iterrows():
        if any(str(v) == keyword for v in row.values):
            return i
    return 0


def _parse_excel(path: Path) -> pd.DataFrame:
    """成分表Excelをパースして食品別・栄養素列のDataFrameを返す"""
    # シート一覧を確認
    xl = pd.ExcelFile(path, engine="openpyxl")
    sheet_names = xl.sheet_names

    # 「本表」「一般成分」「全食品」「All」などのシートを探す
    target_sheet = None
    for name in sheet_names:
        if any(kw in str(name) for kw in ["本表", "全食品", "一般成分", "All"]):
            target_sheet = name
            break
    if target_sheet is None:
        # 最初のシートを使う
        target_sheet = sheet_names[0]

    logger.info("Using sheet: %s", target_sheet)

    # ヘッダー行を探しながら読み込む
    # まず生データとして読み込む
    raw = pd.read_excel(path, sheet_name=target_sheet, header=None, engine="openpyxl")

    # 食品番号・食品名・成分値のある行を探す
    # 日本食品標準成分表2020年版（八訂）では通常、行4に「食品名」、行5に「エネルギー」等がある
    name_row = None
    nutrient_row = None
    
    for i in range(min(20, len(raw))):
        row_vals = [str(v) for v in raw.iloc[i].tolist()]
        row_str = " ".join(row_vals)
        if "食品名" in row_str and name_row is None:
            name_row = i
        if ("エネルギー" in row_str or "たんぱく質" in row_str) and nutrient_row is None:
            nutrient_row = i
            
        if name_row is not None and nutrient_row is not None:
            break

    if name_row is None:
        logger.warning("Header '食品名' not found. Defaulting to header=2.")
        return pd.read_excel(path, sheet_name=target_sheet, header=2, engine="openpyxl")

    # ヘッダーが複数行にわたる場合（name_row != nutrient_row）、それらを結合して列名を作成する
    start_row = name_row
    end_row = nutrient_row if nutrient_row is not None else name_row
    
    # データ部分を読み込む
    df = pd.read_excel(path, sheet_name=target_sheet, header=end_row, engine="openpyxl")
    
    # 列名の補正: 複数行ヘッダーの情報を統合する
    # df.columnsにはend_row（nutrient_row）の内容が入っている
    # name_row（start_row）の内容も加味して列名を生成
    header_raw = raw.iloc[start_row:end_row+1]
    new_columns = []
    for col_idx in range(len(df.columns)):
        # 複数行の値を結合し、重複やNaNを除去
        parts = []
        for r in range(start_row, end_row + 1):
            val = str(raw.iloc[r, col_idx]).strip()
            if val != "nan" and val != "None":
                parts.append(val)
        
        col_name = " ".join(dict.fromkeys(parts)) # 重複除去しつつ順序維持
        if not col_name:
            col_name = f"Unnamed_{col_idx}"
        new_columns.append(col_name)
    
    df.columns = new_columns
    return df


def _normalize_nutrients(df: pd.DataFrame) -> pd.DataFrame:
    """栄養素列を標準化して返す"""
    # 列名に含まれる文字列で部分マッチ
    col_map: dict[str, str] = {}

    # kcal列
    for col in df.columns:
        col_str = str(col)
        if re.search(r"エネルギー.*kcal|kcal.*エネルギー|エネルギー（kcal）|エネルギー\(kcal\)", col_str):
            col_map["energy_kcal"] = col
            break
    # kJ列でkJ→kcal変換（kcalがない場合）
    if "energy_kcal" not in col_map:
        for col in df.columns:
            if re.search(r"エネルギー.*kJ|エネルギー\(kJ\)", str(col)):
                col_map["energy_kj"] = col
                break

    # たんぱく質
    for col in df.columns:
        if re.search(r"たんぱく質$|たんぱく質\s", str(col)):
            col_map["protein"] = col
            break
    if "protein" not in col_map:
        for col in df.columns:
            if "たんぱく質" in str(col):
                col_map["protein"] = col
                break

    # 脂質
    for col in df.columns:
        if re.search(r"脂\s*質", str(col)):
            col_map["fat"] = col
            break
    if "fat" not in col_map:
        for col in df.columns:
            if "脂質" in str(col):
                col_map["fat"] = col
                break

    # 炭水化物
    for col in df.columns:
        if re.search(r"^炭水化物$|炭水化物\s", str(col)):
            col_map["carb"] = col
            break
    if "carb" not in col_map:
        for col in df.columns:
            if "炭水化物" in str(col):
                col_map["carb"] = col
                break

    # 食塩相当量
    for col in df.columns:
        if "食塩相当量" in str(col):
            col_map["salt"] = col
            break

    # ナトリウム
    for col in df.columns:
        if re.search(r"^ナトリウム$|ナトリウム\s", str(col)):
            col_map["sodium"] = col
            break
    if "sodium" not in col_map:
        for col in df.columns:
            if "ナトリウム" in str(col):
                col_map["sodium"] = col
                break

    # 食物繊維
    for col in df.columns:
        if "食物繊維総量" in str(col):
            col_map["fiber"] = col
            break
    if "fiber" not in col_map:
        for col in df.columns:
            if "食物繊維" in str(col):
                col_map["fiber"] = col
                break

    # 糖質
    for col in df.columns:
        if re.search(r"^糖質$", str(col)):
            col_map["sugar"] = col
            break

    # 食品名列
    food_name_col = None
    for col in df.columns:
        if str(col) == "食品名":
            food_name_col = col
            break
    if food_name_col is None:
        for col in df.columns:
            if "食品名" in str(col):
                food_name_col = col
                break

    # 食品番号列
    food_id_col = None
    for col in df.columns:
        if re.search(r"食品番号|食品\s*番号", str(col)):
            food_id_col = col
            break

    # 食品群列
    food_group_col = None
    for col in df.columns:
        if re.search(r"食品群|大分類", str(col)):
            food_group_col = col
            break

    if food_name_col is None:
        # まだ見つからない場合、1カラム目（インデックスではなく実データのある最初の列付近）を食品名とみなす
        for col in df.columns:
            if "食品名" in str(col):
                food_name_col = col
                break
        if food_name_col is None:
            # 八訂Excelの構造上、4列目(索引番号の次)に食品名が来ることが多い
            if len(df.columns) > 3:
                food_name_col = df.columns[3]
            else:
                raise ValueError("食品名列が見つかりませんでした。Excelの形式を確認してください。")

    # 取得できた列だけ選択
    selected_cols = {}
    if food_id_col:
        selected_cols["food_id"] = food_id_col
    if food_group_col:
        selected_cols["food_group"] = food_group_col
    selected_cols["food_name"] = food_name_col
    selected_cols.update(col_map)

    rename_map = {v: k for k, v in selected_cols.items()}
    result = df[list(selected_cols.values())].rename(columns=rename_map).copy()

    # 食品名がNaNの行を除去
    result = result.dropna(subset=["food_name"])
    result = result[result["food_name"].astype(str).str.strip() != ""]
    # 「Tagnames」や「単位」などの非データ行を除去
    result = result[~result["food_name"].astype(str).str.contains(r"Tagnames|単位|Tagname", na=False)]
    result = result[~result["food_name"].astype(str).str.match(r"^[\d\.\s]+$")]

    # kJ → kcal 変換（kcal列がなくkJ列がある場合）
    if "energy_kcal" not in result.columns and "energy_kj" in result.columns:
        result["energy_kcal"] = pd.to_numeric(result["energy_kj"], errors="coerce") / 4.184

    # 数値列をfloatに変換（"Tr"=微量→0、"－"=データなし→NaN）
    nutrient_keys = ["energy_kcal", "protein", "fat", "carb", "salt", "sodium", "fiber", "sugar"]
    for key in nutrient_keys:
        if key in result.columns:
            result[key] = (
                result[key]
                .astype(str)
                .str.strip()
                .replace({"Tr": "0.01", "tr": "0.01", "−": "", "－": "", "(0)": "0", "(Tr)": "0.01"})
            )
            result[key] = pd.to_numeric(result[key], errors="coerce")

    # ナトリウム(mg) → 食塩相当量(g) の計算（食塩列がない場合）
    if "salt" not in result.columns and "sodium" in result.columns:
        result["salt"] = result["sodium"] * 2.54 / 1000

    result = result.reset_index(drop=True)
    return result


# ──────────────────────────────────────────────────────────────
# 公開API
# ──────────────────────────────────────────────────────────────

def load_food_db(force_refresh: bool = False) -> pd.DataFrame:
    """
    食品成分データベースを読み込む（初回はDL・以降はキャッシュ利用）

    Returns
    -------
    pd.DataFrame
        columns: food_name, energy_kcal, protein, fat, carb, salt, ...
        値は 100g あたり
    """
    if not force_refresh and CACHE_FILE.exists():
        return pd.read_parquet(CACHE_FILE)

    excel_path = _ensure_excel()
    raw_df = _parse_excel(excel_path)
    df = _normalize_nutrients(raw_df)

    # キャッシュ保存
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE_FILE, index=False)
    return df


def search_foods(db: pd.DataFrame, query: str, top_n: int = 30) -> pd.DataFrame:
    """
    食品名で部分一致検索

    Parameters
    ----------
    db : pd.DataFrame  load_food_db() の返り値
    query : str        検索文字列
    top_n : int        最大返却件数

    Returns
    -------
    pd.DataFrame  マッチした食品のサブセット
    """
    if not query.strip():
        return db.head(top_n)
    mask = db["food_name"].astype(str).str.contains(query, na=False)
    return db[mask].head(top_n)


def get_nutrient_vector(food_row: pd.Series, nutrients: list[str]) -> list[float]:
    """
    指定した栄養素の値リスト（100g当たり）を返す。値がない場合は0。
    """
    return [float(food_row.get(n, 0) or 0) for n in nutrients]
