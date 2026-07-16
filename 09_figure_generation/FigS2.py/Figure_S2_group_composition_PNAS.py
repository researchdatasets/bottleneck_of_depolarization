# -*- coding: utf-8 -*-
"""
S1 图5-4补丁版：群体构成变化图（仅保留与 Fig 5-4 相关的代码）
====================================================================
说明：
1) 这是在你现有 S0 / S1 项目框架上的“补丁式”精简版脚本，不重写 Stage A / S0 / S1 核心逻辑；
2) 本文件删除了与 Fig 5-4 无关的 S2 可视化与结果输出逻辑，仅保留：
   - 共同初始 z_pre
   - S0 标准 FJ
   - S1 局部中立（low / mid / high 三档）
   - 三区间构成比例统计
   - 图5-4 与 CSV 输出
3) 仍然强制复用 S0_FJ.py 中的 Stage A、WS 网络与标准 FJ 收敛函数；
4) 若你的论文中 low / mid / high 的预算值不是 20/40/60，只需改 S1_BUDGETS 这一处。

与原脚本相比：
- 新增：compute_opinion_zone_shares()
- 新增：build_s1_composition_table()
- 新增：plot_s1_composition_change()
- 新增：ensure_dir() / save_composition_outputs()
- 修改：main() 改为自动生成 S0、S1-low、S1-mid、S1-high 的构成变化图
- 删除：与 Fig 5-4 无关的 S2 主流程、S0/S1 直方图绘图、分歧度打印等冗余输出
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ===== 强制复用 S0_FJ.py 的 Stage A 与网络函数 =====
from S0_FJ import (
    enhanced_polarization_model,
    watts_strogatz_neighbors,
    fj_update_to_convergence,
)


# ============================================================
# Reusable composition-figure style (Figure S2 / S5 / S8)
# Exact category colors copied from Figure S12 (S4_COMPOSITION_COLORS).
# These display settings do not alter any data or statistical calculation.
# ============================================================
CATEGORY_ORDER = ["Extreme", "Strong", "Moderate/neutral"]

GROUP_COLORS = {
    "Extreme": "#E45756",
    "Strong": "#F2CF5B",
    "Moderate/neutral": "#72B7B2",
}

CATEGORY_COLUMNS = {
    "Extreme": "Extreme_share",
    "Strong": "Strong_share",
    "Moderate/neutral": "ModerateNeutral_share",
}

COMPOSITION_FIGURE_STYLE = {
    "figsize": (8.4, 5.6),
    "bar_width": 0.62,
    "edgecolor": "white",
    "edge_linewidth": 0.7,
    "grid_color": "#D0D0D0",
    "grid_linestyle": ":",
    "grid_linewidth": 0.8,
    "grid_alpha": 0.55,
    "label_fontsize": 11,
    "tick_fontsize": 10,
    "legend_fontsize": 10,
    "png_dpi": 600,
}


# -----------------------------
# 复用原脚本已有逻辑：度数、选点、局部阵营判定、S1更新
# -----------------------------
def degree_array(neighbors) -> np.ndarray:
    return np.array([len(neighbors[i]) for i in range(len(neighbors))], dtype=float)


# 【保留】与原脚本一致：局部阵营自动识别
# 说明：这里不改 S1 的局部中立生成逻辑，只复用原有规则。
def local_camp_mask(z_pre: np.ndarray, band=(0.4, 0.6), side="auto") -> np.ndarray:
    left = z_pre < band[0]
    right = z_pre > band[1]

    if side == "left":
        return left
    if side == "right":
        return right

    if left.sum() > right.sum():
        return left
    if right.sum() > left.sum():
        return right

    neutral_value = 0.5
    left_ext = np.mean(np.abs(z_pre[left] - neutral_value)) if left.any() else 0.0
    right_ext = np.mean(np.abs(z_pre[right] - neutral_value)) if right.any() else 0.0
    return left if left_ext >= right_ext else right


def select_targets(
    z_pre: np.ndarray,
    neighbors,
    stubborn_mask: np.ndarray,
    k: int,
    *,
    neutral_value: float = 0.5,
    method: str = "degree_extremity",   # random / degree / extremity / degree_extremity
    seed: int = 2025,
    candidate_mask: np.ndarray | None = None,
    exclude_stubborn: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = len(z_pre)
    deg = degree_array(neighbors)
    extremity = np.abs(z_pre - neutral_value)

    cand = np.arange(N, dtype=int)
    if candidate_mask is not None:
        cand = cand[candidate_mask[cand]]
    if exclude_stubborn:
        cand = cand[~stubborn_mask[cand]]

    if k <= 0 or len(cand) == 0:
        return np.array([], dtype=int)
    if len(cand) <= k:
        return cand.copy()

    if method == "random":
        return rng.choice(cand, size=k, replace=False)

    if method == "degree":
        score = deg
    elif method == "extremity":
        score = extremity
    else:
        score = deg * (extremity + 1e-12)

    cand_perm = cand[rng.permutation(len(cand))]
    order = np.argsort(-score[cand_perm], kind="mergesort")
    return cand_perm[order[:k]]


def fj_update_to_convergence_expressed_neutral(
    s_init: np.ndarray,
    neighbors,
    stubborn_mask: np.ndarray,
    fixed_mask: np.ndarray,
    *,
    fixed_value: float = 0.5,
    self_weight_normal: float = 150.0,
    self_weight_stubborn: float = 300.0,
    neighbor_weight: float = 0.5,
    max_steps: int = 100,
    tol: float = 1e-6,
):
    """
    与原脚本一致：
    - 不改 s_init
    - 不改 z(0)=z_pre
    - 仅对 fixed_mask 节点在表达层强制为 0.5
    """
    s_init = np.asarray(s_init, dtype=float)
    N = len(s_init)

    fixed_mask = np.asarray(fixed_mask, dtype=bool)
    stubborn_mask = np.asarray(stubborn_mask, dtype=bool)

    w_self = np.where(stubborn_mask, float(self_weight_stubborn), float(self_weight_normal)).astype(float)

    neigh_list = [np.asarray(list(neighbors[i]), dtype=int) for i in range(N)]
    deg = np.array([len(neigh_list[i]) for i in range(N)], dtype=float)
    denom = w_self + deg * float(neighbor_weight)

    z = s_init.copy()
    max_delta = np.inf

    for step in range(1, int(max_steps) + 1):
        z_eff = z.copy()
        z_eff[fixed_mask] = float(fixed_value)

        z_new = np.empty_like(z)
        for i in range(N):
            if fixed_mask[i]:
                z_new[i] = float(fixed_value)
                continue

            if deg[i] == 0:
                z_new[i] = s_init[i]
            else:
                neigh = neigh_list[i]
                z_new[i] = (w_self[i] * s_init[i] + float(neighbor_weight) * float(np.sum(z_eff[neigh]))) / denom[i]

        max_delta = float(np.max(np.abs(z_new - z)))
        z = z_new

        if max_delta < float(tol):
            return z, step, max_delta, w_self

    return z, int(max_steps), max_delta, w_self


# -----------------------------
# 新增：图5-4所需的区间构成统计
# -----------------------------
def compute_opinion_zone_shares(opinions: np.ndarray) -> dict:
    """
    按论文当前口径统计三区间占比。

    区间定义（严格按本次要求）：
    - Extreme: [0.00, 0.20) 和 (0.80, 1.00]
    - Strong: [0.20, 0.40) 和 (0.60, 0.80]
    - ModerateNeutral: [0.40, 0.60]

    说明：
    1) 这里不直接复用可能存在的 compute_metrics()，因为你当前论文对边界口径有明确要求；
    2) 为避免数值误差，先 clip 到 [0,1]；
    3) 三类互斥且覆盖完整。
    """
    x = np.asarray(opinions, dtype=float)
    x = np.clip(x, 0.0, 1.0)
    n = len(x)
    if n == 0:
        return {"Extreme": 0.0, "Strong": 0.0, "ModerateNeutral": 0.0}

    extreme_mask = ((x >= 0.0) & (x < 0.20)) | ((x > 0.80) & (x <= 1.0))
    strong_mask = ((x >= 0.20) & (x < 0.40)) | ((x > 0.60) & (x <= 0.80))
    moderate_mask = (x >= 0.40) & (x <= 0.60)

    shares = {
        "Extreme": float(np.mean(extreme_mask)),
        "Strong": float(np.mean(strong_mask)),
        "ModerateNeutral": float(np.mean(moderate_mask)),
    }

    total = shares["Extreme"] + shares["Strong"] + shares["ModerateNeutral"]
    if not np.isclose(total, 1.0, atol=1e-8):
        # 发生这种情况通常意味着区间口径被改坏了；显式抛错，避免静默错误进论文图。
        raise ValueError(f"三区间占比之和不为1，当前为 {total:.10f}，请检查区间定义。")

    return shares


# -----------------------------
# 新增：把 S0 / S1-low / S1-mid / S1-high 汇总成表
# -----------------------------
def build_s1_composition_table(
    s0: np.ndarray,
    s1_low: np.ndarray,
    s1_mid: np.ndarray,
    s1_high: np.ndarray,
) -> pd.DataFrame:
    rows = []
    group_map = {
        "S0": s0,
        "S1-low": s1_low,
        "S1-mid": s1_mid,
        "S1-high": s1_high,
    }
    for group, opinions in group_map.items():
        shares = compute_opinion_zone_shares(opinions)
        rows.append({
            "Group": group,
            "Extreme_share": shares["Extreme"],
            "Strong_share": shares["Strong"],
            "ModerateNeutral_share": shares["ModerateNeutral"],
        })
    return pd.DataFrame(rows)


# -----------------------------
# 新增：图5-4 绘图函数（优先堆叠柱状图）
# -----------------------------
def _publication_font_family() -> str:
    """Use a common journal font when available, with a portable fallback."""
    available = {font.name for font in font_manager.fontManager.ttflist}
    return "Arial" if "Arial" in available else "DejaVu Sans"


def plot_group_composition(
    data: pd.DataFrame,
    group_labels: list[str],
    output_path: Path,
    *,
    data_group_order: list[str] | None = None,
) -> list[Path]:
    """Draw a reusable 100% stacked composition chart.

    Figure S5 and Figure S8 can reuse this function by supplying their data,
    display labels, data group order, and output path.  The function checks,
    but never renormalizes or changes, the supplied category proportions.
    """
    if data_group_order is None:
        data_group_order = data["Group"].astype(str).tolist()
    if len(group_labels) != len(data_group_order):
        raise ValueError("group_labels and data_group_order must have equal length.")

    df = data.set_index("Group").loc[data_group_order].reset_index()
    category_values = {
        category: df[CATEGORY_COLUMNS[category]].to_numpy(dtype=float)
        for category in CATEGORY_ORDER
    }
    cumulative = np.zeros(len(df), dtype=float)
    for category in CATEGORY_ORDER:
        cumulative += category_values[category]
    if not np.allclose(cumulative, 1.0, atol=1e-8):
        raise ValueError(
            "Each stacked bar must sum to 1.0; observed totals: "
            + np.array2string(cumulative, precision=10)
        )

    style = COMPOSITION_FIGURE_STYLE
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(df))

    with plt.rc_context(
        {
            "font.family": _publication_font_family(),
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    ):
        fig, ax = plt.subplots(figsize=style["figsize"])
        ax.set_axisbelow(True)
        ax.grid(
            axis="y",
            color=style["grid_color"],
            linestyle=style["grid_linestyle"],
            linewidth=style["grid_linewidth"],
            alpha=style["grid_alpha"],
        )

        bottom = np.zeros(len(df), dtype=float)
        for category in CATEGORY_ORDER:
            values = category_values[category]
            ax.bar(
                x,
                values,
                width=style["bar_width"],
                bottom=bottom,
                color=GROUP_COLORS[category],
                edgecolor=style["edgecolor"],
                linewidth=style["edge_linewidth"],
                label=category,
                zorder=3,
            )
            bottom += values

        ax.set_xlabel("Group", fontsize=style["label_fontsize"], labelpad=8)
        ax.set_ylabel("Proportion", fontsize=style["label_fontsize"], labelpad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(group_labels)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.tick_params(axis="both", labelsize=style["tick_fontsize"])
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            frameon=False,
            fontsize=style["legend_fontsize"],
            borderaxespad=0.0,
        )

        # Reserve space for the external legend while keeping compact margins.
        fig.subplots_adjust(left=0.11, right=0.78, bottom=0.14, top=0.97)

        output_files = [
            output_path.with_suffix(".png"),
            output_path.with_suffix(".pdf"),
            output_path.with_suffix(".svg"),
        ]
        fig.savefig(
            output_files[0],
            dpi=style["png_dpi"],
            bbox_inches="tight",
            facecolor="white",
        )
        fig.savefig(output_files[1], bbox_inches="tight", facecolor="white")
        fig.savefig(output_files[2], bbox_inches="tight", facecolor="white")
        plt.close(fig)

    return output_files


def plot_s1_composition_change(
    composition_df: pd.DataFrame, save_path: Path
) -> list[Path]:
    """Figure S2 wrapper; underlying S1-mid data remain unchanged."""
    return plot_group_composition(
        data=composition_df,
        group_labels=["S0", "S1-low", "S1-medium", "S1-high"],
        data_group_order=["S0", "S1-low", "S1-mid", "S1-high"],
        output_path=save_path,
    )


# -----------------------------
# 新增：统一输出目录与保存逻辑
# -----------------------------
def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_composition_outputs(composition_df: pd.DataFrame, results_dir: Path) -> list[Path]:
    composition_df.to_csv(results_dir / "Table_S1_composition_change.csv", index=False, encoding="utf-8-sig")
    return plot_s1_composition_change(
        composition_df,
        results_dir / "Figure_S2_group_composition_local_neutral_exposure",
    )


# -----------------------------
# 新增：单次运行某一档 S1（避免 low/mid/high 写三遍）
# -----------------------------
def run_s1_variant(
    z_pre: np.ndarray,
    neighbors,
    stubborn_mask: np.ndarray,
    *,
    budget_k: int,
    neutral_value: float,
    selection_method: str,
    seed: int = 2025,
):
    camp = local_camp_mask(z_pre, band=(0.4, 0.6), side="auto")
    targets = select_targets(
        z_pre,
        neighbors,
        stubborn_mask,
        budget_k,
        neutral_value=neutral_value,
        method=selection_method,
        seed=seed,
        candidate_mask=camp,
        exclude_stubborn=True,
    )
    fixed_mask = np.zeros(len(z_pre), dtype=bool)
    fixed_mask[targets] = True

    z_post, step, max_delta, _ = fj_update_to_convergence_expressed_neutral(
        s_init=z_pre,
        neighbors=neighbors,
        stubborn_mask=stubborn_mask,
        fixed_mask=fixed_mask,
        fixed_value=neutral_value,
        self_weight_normal=150.0,
        self_weight_stubborn=300.0,
        neighbor_weight=0.5,
        max_steps=100,
        tol=1e-6,
    )
    return z_post, targets, step, max_delta


# -----------------------------
# 主程序：自动生成图5-4与构成表
# -----------------------------
def main():
    # ===== Stage A：严格复用原项目输出 =====
    out = enhanced_polarization_model()
    z_pre = np.asarray(out[1], dtype=float)
    stubborn_mask = np.asarray(out[7], dtype=bool)

    # ===== 与原脚本一致：固定同一张 WS 网络 =====
    ws_k = 10
    ws_p = 0.1
    ws_seed = 123
    neighbors = watts_strogatz_neighbors(len(z_pre), ws_k, ws_p, seed=ws_seed)

    # ===== 统一结果目录 =====
    base_dir = Path(__file__).resolve().parent
    results_dir = ensure_dir(base_dir / "results")

    # ===== S0：标准 FJ（不改原逻辑） =====
    z0, step0, md0, _ = fj_update_to_convergence(
        s_init=z_pre,
        neighbors=neighbors,
        stubborn_mask=stubborn_mask,
        self_weight_normal=150.0,
        self_weight_stubborn=300.0,
        neighbor_weight=0.5,
        max_steps=100,
        tol=1e-6,
    )

    # ===== S1：三档暴露 =====
    # 重要说明：你上传的原脚本只有单档 budget_k=40。
    # 因为当前文件中没有看到论文明确写死的 low/high 数值，这里做最小增量补丁：
    # 把 mid 保持为原值 40，并在其两侧补 low/high。
    # 若你的论文另有设定，只改这里即可，不动其它代码。
    S1_BUDGETS = {
        "S1-low": 20,
        "S1-mid": 40,
        "S1-high": 60,
    }
    neutral_value = 0.5
    selection_method = "degree"   # 与原脚本当前运行设定一致：larger-degree-first

    z1_low, targets_low, step_low, md_low = run_s1_variant(
        z_pre, neighbors, stubborn_mask,
        budget_k=S1_BUDGETS["S1-low"],
        neutral_value=neutral_value,
        selection_method=selection_method,
        seed=2025,
    )
    z1_mid, targets_mid, step_mid, md_mid = run_s1_variant(
        z_pre, neighbors, stubborn_mask,
        budget_k=S1_BUDGETS["S1-mid"],
        neutral_value=neutral_value,
        selection_method=selection_method,
        seed=2025,
    )
    z1_high, targets_high, step_high, md_high = run_s1_variant(
        z_pre, neighbors, stubborn_mask,
        budget_k=S1_BUDGETS["S1-high"],
        neutral_value=neutral_value,
        selection_method=selection_method,
        seed=2025,
    )

    # ===== 输出构成表 =====
    composition_df = build_s1_composition_table(z0, z1_low, z1_mid, z1_high)
    figure_files = save_composition_outputs(composition_df, results_dir)

    # ===== 控制台打印：论文可直接核对 =====
    print("\n================ 图5-4：S1 群体构成变化表 ================")
    print(f"S0 收敛：step={step0}, max_delta={md0:.5e}")
    print(f"S1-low  : k={len(targets_low)},  step={step_low},  max_delta={md_low:.5e}")
    print(f"S1-mid  : k={len(targets_mid)},  step={step_mid},  max_delta={md_mid:.5e}")
    print(f"S1-high : k={len(targets_high)}, step={step_high}, max_delta={md_high:.5e}")
    print(composition_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n[输出文件]")
    for figure_file in figure_files:
        print(figure_file)
    print(results_dir / "Table_S1_composition_change.csv")

    # ===== 顺带检查并在控制台提示 =====
    print("\n[检查说明]")
    print("1) 原脚本已有 S0 最终意见数组，也有单档 S1 最终意见数组，但没有现成的 S1-low / S1-mid / S1-high 三档输出。")
    print("2) 原脚本已有按区间统计的旧思路（通过 compute_metrics 间接输出 extreme/strong/mid），但当前论文对边界口径更明确，因此本补丁单独新增了 compute_opinion_zone_shares()。")
    print("3) 原脚本主要画 before/after 分布图，没有 Fig5-4 所需的‘构成变化堆叠图’，本补丁已补齐。")
    print("4) 你上传的原脚本只有 budget_k=40；因此本补丁默认把 40 作为 S1-mid，并补充 low=20、high=60。若论文正文已写成别的数值，请仅修改 S1_BUDGETS。")


if __name__ == "__main__":
    main()
