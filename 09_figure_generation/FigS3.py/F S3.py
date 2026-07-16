# -*- coding: utf-8 -*-
"""
S1_only.py
仅输出：局部中立暴露策略
说明：
1）不要覆盖原来的 S0_FJ.py
2）本文件与 S0_FJ.py 放在同一目录下
3）运行本文件，而不是运行 S0_FJ.py
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 只复用原始 S0_FJ.py 中已经有的基础函数
from S0_FJ import (
    enhanced_polarization_model,
    watts_strogatz_neighbors,
    compute_metrics,
)


def configure_publication_fonts():
    """Use a common English journal font with a portable fallback."""
    candidates = ["Arial", "Helvetica", "DejaVu Sans"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["font.sans-serif"] = [name]
            break

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.default"] = "regular"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def compute_disagreement(x: np.ndarray, neighbors) -> float:
    """
    分歧度：网络边上的平均绝对差异。
    """
    x = np.asarray(x, dtype=float)
    total = 0.0
    m_edges = 0
    for i in range(len(x)):
        for j in neighbors[i]:
            if j > i:
                total += abs(x[i] - x[j])
                m_edges += 1
    return total / m_edges if m_edges > 0 else 0.0


def compute_metrics_with_disagreement(x: np.ndarray, neighbors):
    var, extreme, strong, mid = compute_metrics(x)
    dis = compute_disagreement(x, neighbors)
    return var, extreme, strong, mid, dis


def print_metrics_block(group_name: str, pre: np.ndarray, post: np.ndarray, neighbors) -> None:
    var_pre, ext_pre, strong_pre, mid_pre, dis_pre = compute_metrics_with_disagreement(pre, neighbors)
    var_post, ext_post, strong_post, mid_post, dis_post = compute_metrics_with_disagreement(post, neighbors)

    print(f"\n================ {group_name} ================")
    print(f"方差（极化指数）：干预前 = {var_pre:.4f}  →  干预后 = {var_post:.4f}")
    print(f"分歧度：干预前 = {dis_pre:.4f}  →  干预后 = {dis_post:.4f}")
    print(f"极端派比例：干预前 = {ext_pre:.3f}  →  干预后 = {ext_post:.3f}")
    print(f"强倾向派比例：干预前 = {strong_pre:.3f}  →  干预后 = {strong_post:.3f}")
    print(f"温和中立比例：干预前 = {mid_pre:.3f}  →  干预后 = {mid_post:.3f}")


def degree_array(neighbors) -> np.ndarray:
    return np.array([len(neighbors[i]) for i in range(len(neighbors))], dtype=float)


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
    method: str = "degree",
    seed: int = 2025,
    candidate_mask: np.ndarray | None = None,
    exclude_stubborn: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    deg = degree_array(neighbors)
    extremity = np.abs(z_pre - neutral_value)

    cand = np.arange(len(z_pre), dtype=int)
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

    if method == "extremity":
        score = extremity
    elif method == "degree_extremity":
        score = deg * (extremity + 1e-12)
    else:
        score = deg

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
    局部中立暴露策略：
    每一步中，对 selected nodes 强制表达中立值 0.5，其余节点按 FJ 同步更新。
    """
    s_init = np.asarray(s_init, dtype=float)
    fixed_mask = np.asarray(fixed_mask, dtype=bool)
    stubborn_mask = np.asarray(stubborn_mask, dtype=bool)

    N = len(s_init)
    z = s_init.copy()

    w_self = np.where(stubborn_mask, float(self_weight_stubborn), float(self_weight_normal)).astype(float)
    neigh_list = [np.asarray(list(neighbors[i]), dtype=int) for i in range(N)]
    deg = np.array([len(neigh_list[i]) for i in range(N)], dtype=float)
    denom = w_self + deg * float(neighbor_weight)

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
                z_new[i] = (
                    w_self[i] * s_init[i] +
                    float(neighbor_weight) * float(np.sum(z_eff[neigh]))
                ) / denom[i]

        max_delta = float(np.max(np.abs(z_new - z)))
        z = z_new

        if max_delta < float(tol):
            return z, step, max_delta, w_self

    return z, int(max_steps), max_delta, w_self


def plot_figure_s3(
    pre_opinion,
    post_opinion,
    neighbors,
    w_self,
    neighbor_weight,
    bins=20,
    output_path: Path | None = None,
):
    """Draw and export the two-panel Figure S3 without changing plot data."""
    pre_opinion = np.asarray(pre_opinion, dtype=float)
    post_opinion = np.asarray(post_opinion, dtype=float)
    N = len(pre_opinion)

    deg = np.array([len(neighbors[i]) for i in range(N)], dtype=float)
    node_centrality = deg / max(N - 1, 1)

    w_self_arr = np.asarray(w_self, dtype=float)
    if w_self_arr.ndim == 0:
        w_self_arr = np.full(N, float(w_self_arr))

    influence_sensitivity = (deg * neighbor_weight) / (w_self_arr + deg * neighbor_weight + 1e-12)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.5, 5.2),
        constrained_layout=True,
    )
    fig.patch.set_facecolor("white")

    cmap = plt.get_cmap("Spectral_r")
    norm = plt.Normalize(
        vmin=float(np.min(influence_sensitivity)),
        vmax=float(np.max(influence_sensitivity)),
    )

    # 左图：分布对比
    ax1 = axes[0]
    if isinstance(bins, int):
        bin_edges = np.linspace(0.0, 1.0, bins + 1)
    else:
        bin_edges = bins

    ax1.hist(
        pre_opinion,
        bins=bin_edges,
        alpha=0.60,
        color="#8FAFD1",
        edgecolor="none",
        label="Before intervention",
    )
    ax1.hist(
        post_opinion,
        bins=bin_edges,
        alpha=0.60,
        color="#E6B892",
        edgecolor="none",
        label="After intervention",
    )
    ax1.set_xlabel("Opinion", fontsize=11)
    ax1.set_ylabel("Count", fontsize=11)
    ax1.set_title(
        "Opinion Distributions Before and After Intervention",
        fontsize=12,
        pad=10,
    )
    ax1.legend(frameon=False, fontsize=9.5)
    ax1.tick_params(axis="both", labelsize=9.5)
    ax1.text(
        0.02, 0.97, "A",
        transform=ax1.transAxes,
        ha="left", va="top",
        fontsize=13, fontweight="bold",
    )

    # 右图：迁移图
    ax2 = axes[1]
    scatter = ax2.scatter(
        pre_opinion,
        node_centrality,
        c=influence_sensitivity,
        s=10,
        cmap=cmap,
        norm=norm,
        alpha=0.9,
        linewidths=0.0,
    )

    step = max(1, N // 350)
    for i in range(0, N, step):
        arrow_color = cmap(norm(influence_sensitivity[i]))
        ax2.annotate(
            "",
            xy=(post_opinion[i], node_centrality[i]),
            xytext=(pre_opinion[i], node_centrality[i]),
            arrowprops=dict(
                arrowstyle="->",
                lw=0.8,
                alpha=0.75,
                color=arrow_color,
            ),
        )

    ax2.set_xlabel("Opinion", fontsize=11)
    ax2.set_ylabel(
        "Degree centrality\n(higher values indicate more connections)",
        fontsize=11,
        labelpad=10,
    )
    ax2.set_title("Node-Level Opinion Shifts", fontsize=12, pad=10)
    ax2.tick_params(axis="both", labelsize=9.5)
    ax2.text(
        0.02, 0.97, "B",
        transform=ax2.transAxes,
        ha="left", va="top",
        fontsize=13, fontweight="bold",
    )

    for x, ls in [(0.2, ":"), (0.8, ":"), (0.5, "--")]:
        ax2.axvline(x, linestyle=ls, linewidth=1.0, alpha=0.8)

    cbar = fig.colorbar(scatter, ax=ax2, pad=0.025, fraction=0.05)
    cbar.set_label("Susceptibility", fontsize=10, labelpad=8)
    cbar.ax.tick_params(labelsize=9)

    if output_path is None:
        output_path = Path(__file__).resolve().parent / "Figure_S3"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_path.with_suffix(".png")
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, pdf_path]


def main():
    configure_publication_fonts()

    # Stage A
    out = enhanced_polarization_model()
    pre_opinion = np.asarray(out[1], dtype=float)
    stubborn_mask = np.asarray(out[7], dtype=bool)

    # 固定网络
    neighbors = watts_strogatz_neighbors(len(pre_opinion), 10, 0.1, seed=123)

    # 参数
    budget_k = 40
    neutral_value = 0.5
    selection_method = "degree"

    camp = local_camp_mask(pre_opinion, band=(0.4, 0.6), side="auto")
    targets_s1 = select_targets(
        pre_opinion,
        neighbors,
        stubborn_mask,
        budget_k,
        neutral_value=neutral_value,
        method=selection_method,
        seed=2025,
        candidate_mask=camp,
        exclude_stubborn=True,
    )

    fixed_s1 = np.zeros(len(pre_opinion), dtype=bool)
    fixed_s1[targets_s1] = True

    post_opinion, steps, max_delta, w_self = fj_update_to_convergence_expressed_neutral(
        s_init=pre_opinion,
        neighbors=neighbors,
        stubborn_mask=stubborn_mask,
        fixed_mask=fixed_s1,
        fixed_value=neutral_value,
        self_weight_normal=150.0,
        self_weight_stubborn=300.0,
        neighbor_weight=0.5,
        max_steps=100,
        tol=1e-6,
    )

    print(f"\n局部中立暴露策略收敛：迭代步数 = {steps}，最大变化量 = {max_delta:.5e}")
    print(f"选点数量：{len(targets_s1)}")
    print_metrics_block("局部中立暴露策略", pre_opinion, post_opinion, neighbors)

    output_files = plot_figure_s3(
        pre_opinion=pre_opinion,
        post_opinion=post_opinion,
        neighbors=neighbors,
        w_self=w_self,
        neighbor_weight=0.5,
        bins=20,
        output_path=Path(__file__).resolve().parent / "Figure_S3",
    )
    for output_file in output_files:
        print(f"[Saved] {output_file}")


if __name__ == "__main__":
    main()
