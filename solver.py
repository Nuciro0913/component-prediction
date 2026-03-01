"""
solver.py
非負最小二乗法（NNLS）による食材分量予測ソルバー
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls, minimize
from dataclasses import dataclass


@dataclass
class SolverResult:
    """分量予測結果"""
    ingredients: list[str]          # 原材料名
    proportions: np.ndarray         # 重量比率 (0〜1)
    proportions_pct: np.ndarray     # 重量% (0〜100)
    predicted_nutrients: np.ndarray # 予測栄養素ベクトル (= A @ x)
    actual_nutrients: np.ndarray    # 入力栄養素ベクトル
    nutrient_names: list[str]       # 栄養素名リスト
    residual: float                 # 残差ノルム
    fit_score: float                # フィットスコア (0〜1, 高いほど良い)
    total_known: float              # 予測した原材料の合計比率


def solve(
    nutrient_matrix: np.ndarray,  # shape (n_nutrients, n_ingredients)
    target_vector: np.ndarray,    # shape (n_nutrients,)
    ingredient_names: list[str],
    nutrient_names: list[str],
    weight: np.ndarray | None = None,  # 各栄養素の重み
) -> SolverResult:
    """
    NNLS で分量を推定する

    Parameters
    ----------
    nutrient_matrix : shape (n_nutrients, n_ingredients)
        A[i, j] = 原材料j の栄養素i (100g当たり)
    target_vector : shape (n_nutrients,)
        製品の栄養素ベクトル (100g当たり)
    ingredient_names : list[str]
    nutrient_names : list[str]
    weight : optional; 各栄養素の重み（重要な栄養素を強調）

    Returns
    -------
    SolverResult
    """
    n_nutrients, n_ingredients = nutrient_matrix.shape
    b = target_vector.copy().astype(float)

    # ゼロ行(全原材料で0かつ目標も0の栄養素)はスキップ
    # nutrient_matrix shape: (n_nutrients, n_ingredients) → axis=1 で各栄養素行を集約
    all_zero_in_matrix = np.all(nutrient_matrix == 0, axis=1)  # shape: (n_nutrients,)
    valid_mask = ~(all_zero_in_matrix & (b == 0))
    A = nutrient_matrix[valid_mask].astype(float)
    b_valid = b[valid_mask]
    valid_nutrients = [n for n, m in zip(nutrient_names, valid_mask) if m]

    # 重み付け
    if weight is not None:
        w = weight[valid_mask]
    else:
        # デフォルト重み: 各栄養素を正規化して均等に扱う
        # エネルギーは大きな値なので自動正規化
        scale = np.where(b_valid > 0, b_valid, 1.0)
        w = 1.0 / scale

    W = np.diag(w)
    Aw = W @ A
    bw = W @ b_valid

    # ─── Step 1: シンプルな NNLS ───────────────────────────────
    x_nnls, residual_nnls = nnls(Aw, bw)

    # ─── Step 2: 合計≤1 の制約付き最適化 ────────────────────────
    # x の合計が 1 以下（食材の合計重量比率 ≤ 100%）
    # かつ x ≥ 0
    def objective(x: np.ndarray) -> float:
        pred = A @ x
        diff = (pred - b_valid) * w
        return float(np.dot(diff, diff))

    def objective_grad(x: np.ndarray) -> np.ndarray:
        pred = A @ x
        diff = (pred - b_valid) * w
        return 2 * A.T @ (diff * w)

    bounds = [(0, 1.0)] * n_ingredients
    constraints = [
        {"type": "ineq", "fun": lambda x: 1.0 - np.sum(x)}  # Σx ≤ 1
    ]

    result = minimize(
        objective,
        x0=np.clip(x_nnls, 0, 1),
        jac=objective_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 2000},
    )

    x = result.x if result.success else x_nnls
    x = np.clip(x, 0, None)

    # 微小値はゼロとする（ノイズ除去）
    threshold = max(x.max() * 0.001, 1e-6)
    x[x < threshold] = 0

    # 予測栄養素ベクトル（元スケール）
    predicted = A @ x

    # フィットスコア: 1 - (残差ノルム / 目標ノルム)
    target_norm = np.linalg.norm(b_valid * w)
    if target_norm > 0:
        res_norm = np.linalg.norm((predicted - b_valid) * w)
        fit_score = float(max(0.0, 1.0 - res_norm / target_norm))
    else:
        fit_score = 0.0

    # 元の栄養素ベクトルを復元（valid_mask前の長さに戻す）
    pred_full = np.zeros(n_nutrients)
    pred_full[valid_mask] = predicted

    return SolverResult(
        ingredients=ingredient_names,
        proportions=x,
        proportions_pct=x * 100,
        predicted_nutrients=pred_full,
        actual_nutrients=b,
        nutrient_names=nutrient_names,
        residual=float(np.linalg.norm(predicted - b_valid)),
        fit_score=fit_score,
        total_known=float(x.sum()),
    )


def build_nutrient_matrix(
    food_rows: list,  # list of pd.Series
    nutrients: list[str],
) -> np.ndarray:
    """
    food_rows（各食品の成分データ）から栄養素行列を構築する

    Returns
    -------
    np.ndarray shape (n_nutrients, n_ingredients)
    """
    columns = []
    for row in food_rows:
        col = []
        for n in nutrients:
            val = row.get(n, None) if hasattr(row, "get") else getattr(row, n, None)
            col.append(float(val) if val is not None and not (isinstance(val, float) and np.isnan(val)) else 0.0)
        columns.append(col)
    return np.array(columns, dtype=float).T  # (n_nutrients, n_ingredients)
