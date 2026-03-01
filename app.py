"""
app.py
栄養素から食材分量を予測するStreamlitアプリ
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ──────────────────────────────────────────────────────────────
# ページ設定（必ず最初に呼ぶ）
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="食材分量予測アプリ",
    page_icon="🍱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# カスタムCSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@300;400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Noto Sans JP', 'Hiragino Sans', sans-serif;
}

/* ヘッダーグラデーション */
.main-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 40%, #0f3460 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.main-header h1 {
    color: #e2e8f0;
    font-size: 2rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.5px;
}
.main-header p {
    color: #94a3b8;
    margin: 0.5rem 0 0 0;
    font-size: 0.95rem;
}
.accent {
    color: #38bdf8;
}

/* ステップカード */
.step-card {
    background: linear-gradient(145deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

/* 結果カード */
.result-card {
    background: linear-gradient(145deg, #0c1a0c, #0f2a1a);
    border: 1px solid #16a34a40;
    border-radius: 12px;
    padding: 1.5rem;
}

.metric-box {
    background: #1e293b;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    text-align: center;
    border: 1px solid #334155;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #38bdf8;
}
.metric-label {
    font-size: 0.8rem;
    color: #64748b;
    margin-top: 0.2rem;
}

/* バッジ */
.badge {
    display: inline-block;
    background: #0f3460;
    color: #38bdf8;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 0.4rem;
}

/* 警告ボックス */
.info-box {
    background: #172554;
    border-left: 4px solid #3b82f6;
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.85rem;
    color: #bfdbfe;
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# データロード
# ──────────────────────────────────────────────────────────────
from data_loader import load_food_db, search_foods, get_nutrient_vector
from solver import solve, build_nutrient_matrix

NUTRIENTS = ["energy_kcal", "protein", "fat", "carb", "fiber", "salt"]
NUTRIENT_LABELS = {
    "energy_kcal": "エネルギー (kcal)",
    "protein":     "たんぱく質 (g)",
    "fat":         "脂質 (g)",
    "carb":        "炭水化物 (g)",
    "fiber":       "食物繊維 (g)",
    "salt":        "食塩相当量 (g)",
}


@st.cache_resource(show_spinner=False)
def get_db() -> pd.DataFrame:
    return load_food_db()


# ──────────────────────────────────────────────────────────────
# ヘッダー
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🍱 食材分量予測アプリ</h1>
    <p>製品の<span class="accent">栄養成分表</span>と<span class="accent">原材料リスト</span>から、各原材料の配合比率を推定します。<br>
    日本食品標準成分表2020年版（八訂）のデータを基準としています。</p>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# データ読み込み
# ──────────────────────────────────────────────────────────────
with st.spinner("📦 日本食品標準成分表を読み込み中..."):
    try:
        db = get_db()
        st.sidebar.success(f"✅ 成分表読み込み完了\n{len(db):,} 食品")
    except Exception as e:
        st.error(f"❌ データ読み込みエラー: {e}")
        st.stop()

# ──────────────────────────────────────────────────────────────
# サイドバー: サンプルデータ
# ──────────────────────────────────────────────────────────────
st.sidebar.header("📋 サンプルデータ")

SAMPLES = {
    "フレンチドレッシング": {
        "nutrients": {"energy_kcal": 320, "protein": 0.5, "fat": 33.0, "carb": 6.0, "fiber": 0.0, "sugar": 5.5, "salt": 2.8},
        "ingredients": "植物油脂, 醸造酢, 醤油, 砂糖, 食塩",
    },
    "バニラアイスクリーム": {
        "nutrients": {"energy_kcal": 180, "protein": 3.5, "fat": 8.0, "carb": 23.0, "fiber": 0.0, "sugar": 22.0, "salt": 0.1},
        "ingredients": "乳, 砂糖, 卵",
    },
    "みそ汁（豆腐）": {
        "nutrients": {"energy_kcal": 40, "protein": 3.2, "fat": 1.6, "carb": 3.5, "fiber": 0.5, "salt": 1.0},
        "ingredients": "豆腐, 味噌",
    },
}

sample_choice = st.sidebar.selectbox("サンプルを選んで試す", ["（なし）"] + list(SAMPLES.keys()))

if sample_choice != "（なし）":
    sample = SAMPLES[sample_choice]
    st.sidebar.caption("← このデータで Step 1・2 を自動入力します")
else:
    sample = None

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='font-size:0.8rem; color:#64748b;'>
<b>データソース</b><br>
日本食品標準成分表2020年版（八訂）<br>
文部科学省<br><br>
<b>アルゴリズム</b><br>
非負最小二乗法 (NNLS) + SLSQP制約付き最適化
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# 2カラムレイアウト
# ──────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

# ══════════════════════════════════════════════════════════════
# 左カラム: 入力
# ══════════════════════════════════════════════════════════════
with col_left:

    # ── Step 1: 栄養成分表 ──────────────────────────────────────
    st.markdown("### Step 1 — 製品の栄養成分表（100g当たり）")
    st.markdown('<div class="info-box">栄養成分表示の「100g当たり」の値を入力してください。「1食分」表示の場合は換算してください。</div>', unsafe_allow_html=True)

    nutrient_values: dict[str, float] = {}
    cols_n = st.columns(2)
    for i, (key, label) in enumerate(NUTRIENT_LABELS.items()):
        default_val = 0.0
        if sample:
            default_val = float(sample["nutrients"].get(key, 0.0))
        with cols_n[i % 2]:
            nutrient_values[key] = st.number_input(
                label,
                min_value=0.0,
                max_value=10000.0,
                value=default_val,
                step=0.1,
                format="%.1f",
                key=f"nut_{key}",
            )

    st.markdown("---")

    # ── Step 2: 原材料リスト ────────────────────────────────────
    st.markdown("### Step 2 — 原材料リストと食品データベースマッピング")
    st.markdown('<div class="info-box">原材料名をカンマ・改行・読点で区切って入力してください。<br>各原材料の下の検索ボックスで成分表の食品と紐づけてください。</div>', unsafe_allow_html=True)

    default_ingredients = sample["ingredients"] if sample else "植物油脂, 醸造酢, 醤油, 砂糖, 食塩"
    raw_ingredients_text = st.text_area(
        "原材料名（製品ラベルの表示をそのまま貼り付けてOK）",
        value=default_ingredients,
        height=100,
        key="ingredients_text",
        help="成分表との紐づけは下のセクションで行います。"
    )

    # 原材料テキストをパース
    import re as _re
    raw_list = _re.split(r"[,、，\n]+", raw_ingredients_text.strip())
    ingredient_labels = [s.strip() for s in raw_list if s.strip()]

    if not ingredient_labels:
        st.warning("原材料を1つ以上入力してください。")
        st.stop()

    # 各原材料の食品データベースマッピング
    st.markdown("#### 🔗 成分表とのマッピング")
    mappings: dict[str, str | None] = {}  # ingredient_label -> food_name in db

    # セッションステートで検索クエリを保持
    if "search_queries" not in st.session_state:
        st.session_state.search_queries = {}

    for ing_label in ingredient_labels:
        with st.expander(f"🥄 **{ing_label}** を食品成分表で検索", expanded=True):
            query_key = f"q_{ing_label}"
            default_q = st.session_state.search_queries.get(ing_label, ing_label)
            query = st.text_input("検索キーワード", value=default_q, key=query_key)
            st.session_state.search_queries[ing_label] = query

            results = search_foods(db, query, top_n=20)
            if results.empty:
                st.caption("⚠️ 一致する食品が見つかりません。キーワードを変えてみてください。")
                mappings[ing_label] = None
            else:
                options = ["（スキップ）"] + results["food_name"].tolist()
                # デフォルトで最初の候補を選択
                sel = st.selectbox(
                    "成分表の食品を選択",
                    options,
                    index=1,
                    key=f"sel_{ing_label}",
                )
                mappings[ing_label] = sel if sel != "（スキップ）" else None

# ══════════════════════════════════════════════════════════════
# 右カラム: 予測結果
# ══════════════════════════════════════════════════════════════
with col_right:
    st.markdown("### Step 3 — 分量を予測")

    # 有効なマッピング数
    valid_mappings = {k: v for k, v in mappings.items() if v is not None}
    if not valid_mappings:
        st.info("← Step 2 で原材料を食品成分表と紐づけてください。")
        st.stop()

    st.markdown(f"""
    <div style='margin-bottom:0.5rem;'>
        {' '.join(f'<span class="badge">{k}</span>' for k in valid_mappings.keys())}
    </div>
    """, unsafe_allow_html=True)

    predict_btn = st.button("🔍 分量を予測する", type="primary", use_container_width=True)

    if predict_btn:
        # 目標栄養素ベクトルを構築
        target_vec = np.array([nutrient_values.get(n, 0.0) for n in NUTRIENTS], dtype=float)

        if target_vec.sum() == 0:
            st.error("栄養成分の値を入力してください（すべて0になっています）。")
        else:
            # 食品データを取得
            food_rows = []
            ing_names = []
            skipped = []

            for ing_label, food_name in valid_mappings.items():
                row_matches = db[db["food_name"] == food_name]
                if row_matches.empty:
                    skipped.append(ing_label)
                    continue
                food_rows.append(row_matches.iloc[0])
                ing_names.append(ing_label)

            if len(food_rows) < 1:
                st.error("有効な食品マッピングがありません。")
            else:
                # 栄養素行列を構築
                A = build_nutrient_matrix(food_rows, NUTRIENTS)
                nutrient_names = [NUTRIENT_LABELS.get(n, n) for n in NUTRIENTS]

                try:
                    result = solve(
                        nutrient_matrix=A,
                        target_vector=target_vec,
                        ingredient_names=ing_names,
                        nutrient_names=nutrient_names,
                    )

                    # ─────────────────────────────────────
                    # 結果表示
                    # ─────────────────────────────────────
                    fit_pct = int(result.fit_score * 100)
                    fit_color = "#22c55e" if fit_pct >= 70 else "#f59e0b" if fit_pct >= 40 else "#ef4444"

                    cols_m = st.columns(3)
                    with cols_m[0]:
                        st.markdown(f"""<div class="metric-box">
                            <div class="metric-value" style="color:{fit_color}">{fit_pct}%</div>
                            <div class="metric-label">フィットスコア</div>
                        </div>""", unsafe_allow_html=True)
                    with cols_m[1]:
                        st.markdown(f"""<div class="metric-box">
                            <div class="metric-value">{result.total_known*100:.1f}%</div>
                            <div class="metric-label">予測原材料の合計</div>
                        </div>""", unsafe_allow_html=True)
                    with cols_m[2]:
                        st.markdown(f"""<div class="metric-box">
                            <div class="metric-value">{len(ing_names)}</div>
                            <div class="metric-label">原材料数</div>
                        </div>""", unsafe_allow_html=True)

                    st.markdown("---")

                    # ── 円グラフ ─────────────────────────
                    pct_values = result.proportions_pct
                    nonzero_mask = pct_values > 0.05
                    pie_labels = [n for n, m in zip(ing_names, nonzero_mask) if m]
                    pie_values = pct_values[nonzero_mask]

                    # 残余（不明部分）
                    remainder = max(0, 100 - pie_values.sum())
                    if remainder > 0.5:
                        pie_labels.append("（不明/水分等）")
                        pie_values = np.append(pie_values, remainder)

                    colors = px.colors.qualitative.Plotly[:len(pie_labels)]

                    fig_pie = go.Figure(go.Pie(
                        labels=pie_labels,
                        values=pie_values,
                        hole=0.45,
                        textinfo="label+percent",
                        hovertemplate="<b>%{label}</b><br>%{value:.1f}%<extra></extra>",
                        marker=dict(colors=colors, line=dict(color="#0f172a", width=2)),
                    ))
                    fig_pie.update_layout(
                        title="原材料の推定配合比率",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Noto Sans JP", color="#e2e8f0"),
                        legend=dict(font=dict(size=11)),
                        margin=dict(t=50, b=10, l=10, r=10),
                        height=380,
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

                    # ── 棒グラフ ─────────────────────────
                    bar_labels = ing_names
                    bar_values = result.proportions_pct

                    sorted_idx = np.argsort(bar_values)[::-1]
                    bar_labels_s = [bar_labels[i] for i in sorted_idx]
                    bar_values_s = bar_values[sorted_idx]

                    fig_bar = go.Figure(go.Bar(
                        x=bar_values_s,
                        y=bar_labels_s,
                        orientation="h",
                        marker=dict(
                            color=bar_values_s,
                            colorscale="Blues",
                            showscale=False,
                            line=dict(color="rgba(255,255,255,0.1)", width=0.5),
                        ),
                        text=[f"{v:.1f}%" for v in bar_values_s],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>%{x:.1f}%<extra></extra>",
                    ))
                    fig_bar.update_layout(
                        title="原材料別の推定配合量（重量%）",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Noto Sans JP", color="#e2e8f0"),
                        xaxis=dict(
                            title="重量%",
                            gridcolor="#1e293b",
                            zerolinecolor="#334155",
                        ),
                        yaxis=dict(gridcolor="#1e293b"),
                        margin=dict(t=50, b=30, l=10, r=80),
                        height=max(300, len(ing_names) * 45 + 80),
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)

                    # ── 栄養素フィット比較表 ─────────────
                    st.markdown("#### 📊 栄養素フィット確認")
                    st.markdown('<div class="info-box">予測値と入力値の比較です。一致度が高いほど予測精度が良い状態です。</div>', unsafe_allow_html=True)

                    compare_rows = []
                    for i, (key, label) in enumerate(NUTRIENT_LABELS.items()):
                        actual = result.actual_nutrients[i]
                        predicted = result.predicted_nutrients[i]
                        if actual == 0 and predicted == 0:
                            continue
                        error_pct = abs(predicted - actual) / max(actual, 0.1) * 100
                        compare_rows.append({
                            "栄養素": label,
                            "入力値": f"{actual:.1f}",
                            "予測値": f"{predicted:.1f}",
                            "差異": f"{predicted - actual:+.1f}",
                            "誤差率": f"{error_pct:.0f}%",
                        })

                    st.dataframe(
                        pd.DataFrame(compare_rows),
                        hide_index=True,
                        use_container_width=True,
                    )

                    # ── 結果テーブル ─────────────────────
                    st.markdown("#### 🗒️ 原材料別の推定量（g / 100gの製品中）")
                    result_rows = []
                    for name, prop, pct in zip(
                        result.ingredients,
                        result.proportions,
                        result.proportions_pct,
                    ):
                        result_rows.append({
                            "原材料": name,
                            "推定量 (g/100g)": f"{prop*100:.1f}",
                            "重量%": f"{pct:.1f}%",
                        })
                    st.dataframe(
                        pd.DataFrame(result_rows),
                        hide_index=True,
                        use_container_width=True,
                    )

                    if fit_pct < 50:
                        st.warning(
                            "⚠️ フィットスコアが低めです。\n"
                            "考えられる原因:\n"
                            "- 原材料の選択が実際と異なる\n"
                            "- 栄養素データに水分・添加物等が含まれていない\n"
                            "- 認識されていない原材料がある"
                        )

                except Exception as e:
                    st.error(f"予測エラー: {e}")
                    import traceback
                    st.code(traceback.format_exc())
    else:
        st.markdown("""
        <div style='text-align:center; padding: 4rem 2rem; color:#475569;'>
            <div style='font-size:3rem;'>🔍</div>
            <div style='margin-top:1rem; font-size:1rem;'>「分量を予測する」ボタンを押すと<br>結果がここに表示されます</div>
        </div>
        """, unsafe_allow_html=True)
