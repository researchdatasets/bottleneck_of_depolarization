# -*- coding: utf-8 -*-
"""
S3：结构性异质暴露（低/中/高暴露度完整版，对标 S1 / S2 统计口径修正版）
---------------------------------------------------------
修正重点：
1) 严格复用附件一 S0_FJ.py 中的 enhanced_polarization_model() 生成共同 z_pre；
2) 严格复用 run_fj_S0_baseline() 生成 S0；
3) 在同一个 S0 基线网络 neighbors_S0 上，分别构造 S3-low / S3-mid / S3-high；
4) 不串联重连，不改 Stage A，不改 S0 基线生成逻辑；
5) S3 的本质是“改接触结构”，保留独立结构操纵检验图与结构表；
6) 三类群体构成口径与前文 S1 / S2 完全一致，采用互斥区间：
   - Extreme: x < 0.2 or x > 0.8
   - ModerateNeutral: 0.4 <= x <= 0.6
   - Strong: 其余部分
   从而保证 Extreme + Strong + ModerateNeutral = 1。

运行后一次性输出：
- 图5-11：fig_5_11_S3_distribution_compare.png
- 图5-12：fig_5_12_S3_group_composition.png
- 图5-13：fig_5_13_S3_mid_migration.png
- 图5-14：fig_5_14_S3_core_metrics.png
- 图5-15：fig_5_15_S3_structure_check.png
- 表5-3：table_5_3_S3_metrics.csv
- 结构表：table_S3_structure_check.csv
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager


# Figure S7 presentation settings, matched exactly to Figure S1.
KDE_BANDWIDTH = 0.045
FIGURE_S7_ORDER = ["S0", "S3-low", "S3-mid", "S3-high"]
FIGURE_S7_LABELS = {
    "S0": "S0",
    "S3-low": "S3-low",
    "S3-mid": "S3-medium",
    "S3-high": "S3-high",
}
FIGURE_S7_COLORS = {
    "S0": "#1F77B4",
    "S3-low": "#FF7F0E",
    "S3-mid": "#2CA02C",
    "S3-high": "#D62728",
}
FIGURE_S7_LINE_STYLES = {
    "S0": "-",
    "S3-low": "--",
    "S3-mid": "-.",
    "S3-high": ":",
}

# Figure S8 uses the exact three-category palette adopted for Figure S12.
FIGURE_S8_CATEGORY_ORDER = ["Extreme", "Strong", "Moderate/neutral"]
FIGURE_S8_COLORS = {
    "Extreme": "#E45756",
    "Strong": "#F2CF5B",
    "Moderate/neutral": "#72B7B2",
}
FIGURE_S8_GROUP_LABELS = ["S0", "S3-low", "S3-medium", "S3-high"]

# ===== 严格复用附件一 S0_FJ.py =====
from S0_FJ import (
    enhanced_polarization_model,
    configure_matplotlib_fonts,
    run_fj_S0_baseline,
    fj_update_to_convergence,
    compute_metrics,   # 仍保留导入，兼容原项目；本脚本只把它作为可选校验，不直接用其 strong_ratio 入表
)


# =========================
# 基础工具函数
# =========================
def ensure_list_neighbors(neighbors):
    """统一将邻接结构转为 list[list[int]]，避免 set/list 混用。"""
    return [sorted(list(set(nei))) for nei in neighbors]


def compute_variance(opinions):
    opinions = np.asarray(opinions, dtype=float)
    return float(np.var(opinions))


def compute_mad_to_center(opinions, center=0.5):
    opinions = np.asarray(opinions, dtype=float)
    return float(np.mean(np.abs(opinions - center)))


def compute_mutually_exclusive_group_shares(
    opinions,
    extreme_low=0.2,
    extreme_high=0.8,
    moderate_low=0.4,
    moderate_high=0.6,
):
    """
    与前文 S1 / S2 对齐的互斥三类口径：
    - Extreme: x < 0.2 或 x > 0.8
    - ModerateNeutral: 0.4 <= x <= 0.6
    - Strong: 其余区间（0.2 <= x < 0.4, 0.6 < x <= 0.8）

    注意：
    这里采用互斥划分，因此三类占比之和严格等于 1。
    """
    x = np.asarray(opinions, dtype=float)

    extreme_mask = (x < extreme_low) | (x > extreme_high)
    moderate_mask = (x >= moderate_low) & (x <= moderate_high)
    strong_mask = ~(extreme_mask | moderate_mask)

    extreme_ratio = float(np.mean(extreme_mask))
    strong_ratio = float(np.mean(strong_mask))
    moderate_ratio = float(np.mean(moderate_mask))

    # 数值稳健性校正
    total = extreme_ratio + strong_ratio + moderate_ratio
    if total > 0:
        extreme_ratio /= total
        strong_ratio /= total
        moderate_ratio /= total

    return extreme_ratio, strong_ratio, moderate_ratio


def compute_modality_label(opinions, bins=30, center_window=(0.4, 0.6)):
    """
    轻量版分布形态识别，仅用于表格补充或控制台摘要。
    这里不作为正文必须字段，但保留与 S1/S2 风格兼容。
    """
    x = np.asarray(opinions, dtype=float)
    hist, edges = np.histogram(x, bins=bins, range=(0.0, 1.0), density=True)
    mids = (edges[:-1] + edges[1:]) / 2

    left_peak = np.max(hist[mids < center_window[0]]) if np.any(mids < center_window[0]) else 0.0
    mid_peak = np.max(hist[(mids >= center_window[0]) & (mids <= center_window[1])]) if np.any(
        (mids >= center_window[0]) & (mids <= center_window[1])
    ) else 0.0
    right_peak = np.max(hist[mids > center_window[1]]) if np.any(mids > center_window[1]) else 0.0

    if left_peak > mid_peak and right_peak > mid_peak:
        return "Bimodal"
    return "Unimodal/Mixed"


def summarize_opinion_metrics(opinions):
    """
    统一返回与前文 S1 / S2 对齐的指标：
    - variance
    - MAD_to_0.5
    - extreme_ratio
    - strong_ratio
    - moderate_neutral_ratio
    - modality
    """
    variance = compute_variance(opinions)
    mad_to_0_5 = compute_mad_to_center(opinions, center=0.5)
    extreme_ratio, strong_ratio, moderate_ratio = compute_mutually_exclusive_group_shares(opinions)
    modality = compute_modality_label(opinions)

    return {
        "variance": float(variance),
        "mad_to_0_5": float(mad_to_0_5),
        "extreme_ratio": float(extreme_ratio),
        "strong_ratio": float(strong_ratio),
        "moderate_neutral_ratio": float(moderate_ratio),
        "modality": modality,
    }


# =========================
# 结构统计函数
# =========================
def cross_camp_edge_ratio(neighbors, opinions, split=0.5):
    """
    返回：
    - 跨阵营边占比
    - 总边数

    对于 S3 结构检验，统一使用 z_pre 进行阵营划分。
    """
    opinions = np.asarray(opinions, dtype=float)
    camp = (opinions >= split).astype(int)

    total_edges = 0
    cross_edges = 0
    for i, nei in enumerate(neighbors):
        for j in nei:
            if i < j:
                total_edges += 1
                if camp[i] != camp[j]:
                    cross_edges += 1

    if total_edges == 0:
        return 0.0, 0
    return float(cross_edges / total_edges), int(total_edges)


def compute_structure_stats(neighbors, opinions, split=0.5):
    """返回 same_camp_edges / cross_camp_edges / total_edges / cross_camp_edge_ratio。"""
    opinions = np.asarray(opinions, dtype=float)
    camp = (opinions >= split).astype(int)

    same_camp_edges = 0
    cross_camp_edges = 0
    total_edges = 0

    for i, nei in enumerate(neighbors):
        for j in nei:
            if i < j:
                total_edges += 1
                if camp[i] == camp[j]:
                    same_camp_edges += 1
                else:
                    cross_camp_edges += 1

    ratio = 0.0 if total_edges == 0 else float(cross_camp_edges / total_edges)
    return {
        "same_camp_edges": int(same_camp_edges),
        "cross_camp_edges": int(cross_camp_edges),
        "total_edges": int(total_edges),
        "cross_camp_edge_ratio": ratio,
    }


def mean_heterogeneous_neighbor_ratio(neighbors, opinions, split=0.5):
    """平均异质邻居占比。"""
    opinions = np.asarray(opinions, dtype=float)
    camp = (opinions >= split).astype(int)

    ratios = []
    for i, nei in enumerate(neighbors):
        deg = len(nei)
        if deg == 0:
            ratios.append(0.0)
            continue
        hetero = sum(1 for j in nei if camp[i] != camp[j])
        ratios.append(hetero / deg)

    return float(np.mean(ratios)) if ratios else 0.0


# =========================
# S3 结构重连函数
# =========================
def build_heterogeneous_network_from_base(
    base_neighbors,
    opinions,
    rewire_fraction=0.10,
    split=0.5,
    seed=2025,
):
    """
    在同一张 S0 基线网络上做异质重连：
    - 仅删除同阵营边；
    - 每次尝试补上一条不存在的跨阵营边；
    - 尽量保证总边数不变；
    - 返回 (new_neighbors, rewired_edge_count)。
    """
    rng = np.random.default_rng(seed)

    neighbors = [set(nei) for nei in base_neighbors]
    opinions = np.asarray(opinions, dtype=float)
    camp = (opinions >= split).astype(int)

    left_nodes = np.where(camp == 0)[0]
    right_nodes = np.where(camp == 1)[0]

    if len(left_nodes) == 0 or len(right_nodes) == 0:
        return ensure_list_neighbors(neighbors), 0

    same_edges = []
    total_edges = 0
    for i, nei in enumerate(neighbors):
        for j in nei:
            if i < j:
                total_edges += 1
                if camp[i] == camp[j]:
                    same_edges.append((i, j))

    if total_edges == 0 or len(same_edges) == 0:
        return ensure_list_neighbors(neighbors), 0

    target_rewire = int(round(rewire_fraction * total_edges))
    target_rewire = max(1, target_rewire)
    target_rewire = min(target_rewire, len(same_edges))

    rng.shuffle(same_edges)
    rewired_edge_count = 0

    for i, j in same_edges:
        if rewired_edge_count >= target_rewire:
            break

        # 删除原同阵营边
        neighbors[i].discard(j)
        neighbors[j].discard(i)

        created = False

        # 先随机尝试
        for _ in range(300):
            u = int(rng.choice(left_nodes))
            v = int(rng.choice(right_nodes))
            if u != v and (v not in neighbors[u]):
                neighbors[u].add(v)
                neighbors[v].add(u)
                created = True
                rewired_edge_count += 1
                break

        # 随机失败后再做有限扫描
        if not created:
            left_scan = rng.permutation(left_nodes)
            right_scan = rng.permutation(right_nodes)
            for u in left_scan[: min(80, len(left_scan))]:
                found = False
                for v in right_scan[: min(80, len(right_scan))]:
                    if u != v and (v not in neighbors[u]):
                        neighbors[u].add(int(v))
                        neighbors[int(v)].add(int(u))
                        created = True
                        rewired_edge_count += 1
                        found = True
                        break
                if found:
                    break

        # 如果新增失败，则恢复原边
        if not created:
            neighbors[i].add(j)
            neighbors[j].add(i)

    return ensure_list_neighbors(neighbors), int(rewired_edge_count)


# =========================
# 绘图函数
# =========================
def plot_s3_distribution_compare_legacy(results, output_path):
    """图5-11：S0 / S3-low / S3-mid / S3-high 终态意见分布对比图。"""
    order = ["S0", "S3-low", "S3-mid", "S3-high"]
    bins = np.linspace(0.0, 1.0, 31)

    plt.figure(figsize=(10, 6))
    for group in order:
        z_post = np.asarray(results[group]["z_post"], dtype=float)
        plt.hist(
            z_post,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.0,
            label=group,
        )

    plt.xlabel("终态意见")
    plt.ylabel("密度")
    plt.title("图5-11 S3不同暴露度下的意见分布对比图")
    plt.xlim(0.0, 1.0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def manual_gaussian_kde(sample, grid, bandwidth=KDE_BANDWIDTH):
    """Return the same fixed-bandwidth Gaussian KDE used by Figure S1."""
    sample = np.clip(np.asarray(sample, dtype=float), 0.0, 1.0)
    grid = np.asarray(grid, dtype=float)
    if bandwidth <= 0:
        raise ValueError("KDE bandwidth must be positive.")
    standardized = (grid[None, :] - sample[:, None]) / float(bandwidth)
    density = np.exp(-0.5 * standardized**2).sum(axis=0)
    return density / (len(sample) * bandwidth * np.sqrt(2.0 * np.pi))


def configure_figure_s7_style():
    """Apply the journal-style typography and export settings from Figure S1."""
    available = {item.name for item in font_manager.fontManager.ttflist}
    font_name = "Arial" if "Arial" in available else "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.family": font_name,
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def plot_s3_distribution_compare(results, output_path):
    """Plot Figure S7 as overlaid step-density histograms."""
    original_rc_params = plt.rcParams.copy()
    configure_figure_s7_style()
    bins = np.linspace(0.0, 1.0, 31)

    fig, ax = plt.subplots(figsize=(7.1, 4.45), dpi=150)
    for group in FIGURE_S7_ORDER:
        z_post = np.asarray(results[group]["z_post"], dtype=float)
        ax.hist(
            z_post,
            bins=bins,
            density=True,
            histtype="step",
            color=FIGURE_S7_COLORS[group],
            linewidth=1.8,
            label=FIGURE_S7_LABELS[group],
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)
    ax.set_xticks(np.linspace(0.0, 1.0, 6))
    ax.set_xlabel("Opinion")
    ax.set_ylabel("Density")
    ax.grid(False)
    ax.legend(loc="upper right", frameon=True, edgecolor="#BFBFBF")
    fig.tight_layout(pad=0.6)

    output_path = os.path.abspath(output_path)
    output_stem, _ = os.path.splitext(output_path)
    paths = [
        output_stem + ".png",
        output_stem + ".pdf",
        output_stem + ".svg",
    ]
    fig.savefig(paths[0], dpi=600, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(original_rc_params)
    return paths


def plot_s3_group_composition(results, output_path):
    """Plot Figure S8 as a 100% stacked composition chart."""
    order = ["S0", "S3-low", "S3-mid", "S3-high"]

    extreme = [results[g]["extreme_ratio"] for g in order]
    strong = [results[g]["strong_ratio"] for g in order]
    moderate = [results[g]["moderate_neutral_ratio"] for g in order]

    x = np.arange(len(order))
    width = 0.62
    original_rc_params = plt.rcParams.copy()
    configure_figure_s7_style()

    fig, ax = plt.subplots(figsize=(7.1, 4.45), dpi=150)
    ax.bar(
        x,
        extreme,
        width=width,
        color=FIGURE_S8_COLORS["Extreme"],
        edgecolor="white",
        linewidth=0.8,
        label="Extreme",
        zorder=3,
    )
    ax.bar(
        x,
        strong,
        width=width,
        bottom=extreme,
        color=FIGURE_S8_COLORS["Strong"],
        edgecolor="white",
        linewidth=0.8,
        label="Strong",
        zorder=3,
    )
    ax.bar(
        x,
        moderate,
        width=width,
        bottom=np.asarray(extreme) + np.asarray(strong),
        color=FIGURE_S8_COLORS["Moderate/neutral"],
        edgecolor="white",
        linewidth=0.8,
        label="Moderate/neutral",
        zorder=3,
    )

    ax.set_xticks(x, labels=FIGURE_S8_GROUP_LABELS)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_ylabel("Proportion")
    ax.grid(axis="y", color="#BFBFBF", linestyle=":", linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout(pad=0.6)

    output_path = os.path.abspath(output_path)
    output_stem, _ = os.path.splitext(output_path)
    paths = [
        output_stem + ".png",
        output_stem + ".pdf",
        output_stem + ".svg",
    ]
    fig.savefig(paths[0], dpi=600, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(original_rc_params)
    return paths


def plot_s3_mid_migration(z_pre, z_post_s3_mid, output_path, n_bins=10):
    """Plot the row-normalized S3-medium opinion transition matrix."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    H, xedges, yedges = np.histogram2d(z_pre, z_post_s3_mid, bins=[bins, bins])

    row_sums = H.sum(axis=1, keepdims=True)
    H_norm = np.divide(H, row_sums, out=np.zeros_like(H), where=row_sums > 0)

    original_rc_params = plt.rcParams.copy()
    configure_figure_s7_style()
    fig, ax = plt.subplots(figsize=(7.1, 5.6), dpi=150)
    im = ax.imshow(
        H_norm.T,
        origin="lower",
        aspect="auto",
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
        vmin=0.0,
        vmax=max(0.2, float(np.nanmax(H_norm))) if np.size(H_norm) > 0 else 1.0,
        cmap="YlOrRd",
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Row-normalized transition proportion")
    ax.set_xlabel("Initial opinion")
    ax.set_ylabel("Final opinion under S3-medium")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    fig.tight_layout(pad=0.8)

    output_path = os.path.abspath(output_path)
    output_stem, _ = os.path.splitext(output_path)
    paths = [output_stem + ".png", output_stem + ".pdf"]
    fig.savefig(paths[0], dpi=600, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(original_rc_params)
    return paths


def plot_s3_core_metrics(results, output_path):
    """图5-14：S3 不同暴露度下核心指标变化图。"""
    order = ["S0", "S3-low", "S3-mid", "S3-high"]
    x = [results[g]["rewire_fraction"] for g in order]
    variance = [results[g]["variance"] for g in order]
    mad = [results[g]["mad_to_0_5"] for g in order]

    plt.figure(figsize=(10, 6))
    plt.plot(x, variance, marker="o", linewidth=2, label="Variance")
    plt.plot(x, mad, marker="s", linewidth=2, label="MAD_to_0.5")

    for idx, group in enumerate(order):
        plt.annotate(group, (x[idx], variance[idx]), textcoords="offset points", xytext=(0, 8), ha="center")

    plt.xlabel("rewire_fraction")
    plt.ylabel("指标值")
    plt.title("图5-14 S3不同暴露度下核心指标变化图")
    plt.xticks(x, [f"{v:.2f}" for v in x])
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_s3_structure_check(results, output_path):
    """Plot Figure S9 while preserving both original structure metrics."""
    order = ["S0", "S3-low", "S3-mid", "S3-high"]
    group_labels = ["S0", "S3-low", "S3-medium", "S3-high"]
    x = np.arange(len(order))
    width = 0.35

    cross_ratio = [results[g]["cross_camp_edge_ratio"] for g in order]
    hetero_neighbor_ratio = [results[g]["mean_heterogeneous_neighbor_ratio"] for g in order]

    original_rc_params = plt.rcParams.copy()
    configure_figure_s7_style()
    fig, ax = plt.subplots(figsize=(7.1, 4.45), dpi=150)
    ax.bar(
        x - width / 2,
        cross_ratio,
        width=width,
        color="#1F77B4",
        label="Cross-camp edge ratio",
        zorder=3,
    )
    ax.bar(
        x + width / 2,
        hetero_neighbor_ratio,
        width=width,
        color="#FF7F0E",
        label="Mean heterogeneous neighbor ratio",
        zorder=3,
    )

    ax.set_xticks(x, labels=group_labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_ylabel("Proportion")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout(pad=0.6)

    output_path = os.path.abspath(output_path)
    output_stem, _ = os.path.splitext(output_path)
    paths = [
        output_stem + ".png",
        output_stem + ".pdf",
        output_stem + ".svg",
    ]
    fig.savefig(paths[0], dpi=600, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(original_rc_params)
    return paths


# =========================
# 结果整理函数
# =========================
def build_result_record(
    group_name,
    rewire_fraction,
    z_post,
    neighbors,
    steps,
    max_delta,
    rewired_edge_count,
    structure_opinions,
):
    # ===== 关键修正：不再直接把 compute_metrics() 的 strong_ratio 写入正文表 =====
    opinion_stats = summarize_opinion_metrics(z_post)

    structure_stats = compute_structure_stats(neighbors, structure_opinions, split=0.5)
    mean_hetero_ratio = mean_heterogeneous_neighbor_ratio(neighbors, structure_opinions, split=0.5)

    # 可选：与旧函数做个轻量兼容校验（不影响主逻辑）
    try:
        _ = compute_metrics(z_post)
    except Exception:
        pass

    record = {
        "group": group_name,
        "rewire_fraction": float(rewire_fraction),
        "z_post": np.asarray(z_post, dtype=float),

        "variance": float(opinion_stats["variance"]),
        "mad_to_0_5": float(opinion_stats["mad_to_0_5"]),
        "extreme_ratio": float(opinion_stats["extreme_ratio"]),
        "strong_ratio": float(opinion_stats["strong_ratio"]),
        "moderate_neutral_ratio": float(opinion_stats["moderate_neutral_ratio"]),
        "modality": opinion_stats["modality"],

        "cross_camp_edge_ratio": float(structure_stats["cross_camp_edge_ratio"]),
        "same_camp_edges": int(structure_stats["same_camp_edges"]),
        "cross_camp_edges": int(structure_stats["cross_camp_edges"]),
        "total_edges": int(structure_stats["total_edges"]),
        "mean_heterogeneous_neighbor_ratio": float(mean_hetero_ratio),

        "rewired_edge_count": int(rewired_edge_count),
        "steps": int(steps),
        "max_delta": float(max_delta),
        "neighbors": neighbors,
    }
    return record


# =========================
# 主程序
# =========================
def main():
    configure_matplotlib_fonts()
    output_dir = os.path.abspath(os.path.dirname(__file__))
    os.makedirs(output_dir, exist_ok=True)

    # ---------- Stage A：严格复用附件一 ----------
    ret = enhanced_polarization_model()
    if not isinstance(ret, (tuple, list)) or len(ret) < 3:
        raise ValueError("enhanced_polarization_model() 返回值长度异常，无法解析 z_pre 与 stubborn_mask。")

    # 按你现有脚本兼容口径：第2项为 opinions_final，最后一项为 stubborn_mask
    z_pre = np.asarray(ret[1], dtype=float).copy()
    stubborn_mask = np.asarray(ret[-1]).astype(bool)

    # ---------- S0：严格复用基线 ----------
    z_post_S0, steps0, max_delta0, neighbors_S0, w_self_S0, neighbor_weight = run_fj_S0_baseline(z_pre, stubborn_mask)
    neighbors_S0 = ensure_list_neighbors(neighbors_S0)

    # 从 S0 提取权重，确保 S3 保持同一套 FJ 参数
    normal_weights = np.asarray(w_self_S0, dtype=float)[~stubborn_mask]
    stubborn_weights = np.asarray(w_self_S0, dtype=float)[stubborn_mask]
    self_weight_normal = float(np.median(normal_weights)) if normal_weights.size > 0 else 150.0
    self_weight_stubborn = float(np.median(stubborn_weights)) if stubborn_weights.size > 0 else 300.0

    results = {}
    results["S0"] = build_result_record(
        group_name="S0",
        rewire_fraction=0.00,
        z_post=z_post_S0,
        neighbors=neighbors_S0,
        steps=steps0,
        max_delta=max_delta0,
        rewired_edge_count=0,
        structure_opinions=z_pre,
    )

    # ---------- S3 三档：必须全部从同一个 neighbors_S0 出发 ----------
    s3_settings = {
        "S3-low": {"rewire_fraction": 0.05, "seed": 2025},
        "S3-mid": {"rewire_fraction": 0.10, "seed": 2026},
        "S3-high": {"rewire_fraction": 0.15, "seed": 2027},
    }

    for group_name, cfg in s3_settings.items():
        neighbors_s3, rewired_edge_count = build_heterogeneous_network_from_base(
            base_neighbors=neighbors_S0,
            opinions=z_pre,
            rewire_fraction=cfg["rewire_fraction"],
            split=0.5,
            seed=cfg["seed"],
        )

        z_post_s3, steps_s3, max_delta_s3, _ = fj_update_to_convergence(
            s_init=z_pre,
            neighbors=neighbors_s3,
            stubborn_mask=stubborn_mask,
            self_weight_normal=self_weight_normal,
            self_weight_stubborn=self_weight_stubborn,
            neighbor_weight=neighbor_weight,
            max_steps=100,
            tol=1e-6,
        )

        results[group_name] = build_result_record(
            group_name=group_name,
            rewire_fraction=cfg["rewire_fraction"],
            z_post=z_post_s3,
            neighbors=neighbors_s3,
            steps=steps_s3,
            max_delta=max_delta_s3,
            rewired_edge_count=rewired_edge_count,
            structure_opinions=z_pre,
        )

    # ---------- 图 5-11 到 图 5-15 ----------
    plot_s3_distribution_compare(
        results,
        os.path.join(output_dir, "Figure_S7.png"),
    )

    plot_s3_group_composition(
        results,
        os.path.join(output_dir, "Figure_S8.png"),
    )

    default_s10_output_dir = os.path.join(
        os.path.expanduser("~"), "Desktop", "pnas图表的统一修改", "S10"
    )
    s10_output_dir = os.path.abspath(
        os.environ.get("FIGURE_S10_OUTPUT_DIR", default_s10_output_dir)
    )
    os.makedirs(s10_output_dir, exist_ok=True)
    plot_s3_mid_migration(
        z_pre=z_pre,
        z_post_s3_mid=results["S3-mid"]["z_post"],
        output_path=os.path.join(s10_output_dir, "Figure_S10.png"),
    )

    plot_s3_core_metrics(
        results,
        os.path.join(output_dir, "fig_5_14_S3_core_metrics.png"),
    )

    plot_s3_structure_check(
        results,
        os.path.join(output_dir, "Figure_S9.png"),
    )

    # ---------- 表 5-3：S3 核心指标表 ----------
    # 这次对齐 S1 / S2 风格，加入 modality
    order = ["S0", "S3-low", "S3-mid", "S3-high"]
    metrics_rows = []
    structure_rows = []

    for group in order:
        rec = results[group]
        metrics_rows.append({
            "group": rec["group"],
            "rewire_fraction": rec["rewire_fraction"],
            "variance": rec["variance"],
            "MAD_to_0.5": rec["mad_to_0_5"],
            "extreme_ratio": rec["extreme_ratio"],
            "strong_ratio": rec["strong_ratio"],
            "moderate_neutral_ratio": rec["moderate_neutral_ratio"],
            "modality": rec["modality"],
            "cross_camp_edge_ratio": rec["cross_camp_edge_ratio"],
            "total_edges": rec["total_edges"],
            "convergence_steps": rec["steps"],
            "convergence_max_delta": rec["max_delta"],
        })

        structure_rows.append({
            "group": rec["group"],
            "same_camp_edges": rec["same_camp_edges"],
            "cross_camp_edges": rec["cross_camp_edges"],
            "cross_camp_edge_ratio": rec["cross_camp_edge_ratio"],
            "rewired_edge_count": rec["rewired_edge_count"],
            "total_edges": rec["total_edges"],
        })

    metrics_df = pd.DataFrame(metrics_rows)
    structure_df = pd.DataFrame(structure_rows)

    metrics_df.to_csv(
        os.path.join(output_dir, "table_5_3_S3_metrics.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    structure_df.to_csv(
        os.path.join(output_dir, "table_S3_structure_check.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    # ---------- 控制台摘要 ----------
    print("\n================ S3 结构性异质暴露：运行完成 ================")
    print("输出目录：{}".format(output_dir))
    print("已生成：")
    print("- 图5-11 fig_5_11_S3_distribution_compare.png")
    print("- 图5-12 fig_5_12_S3_group_composition.png")
    print("- 图5-13 fig_5_13_S3_mid_migration.png")
    print("- 图5-14 fig_5_14_S3_core_metrics.png")
    print("- 图5-15 fig_5_15_S3_structure_check.png")
    print("- 表5-3 table_5_3_S3_metrics.csv")
    print("- 结构表 table_S3_structure_check.csv")

    print("\n核心摘要：")
    for group in order:
        rec = results[group]
        print(
            "{group}: r={r:.2f}, variance={var:.4f}, MAD={mad:.4f}, "
            "Extreme={ext:.3f}, Strong={strong:.3f}, Moderate={mid:.3f}, "
            "cross_ratio={cross:.4f}, steps={steps}, max_delta={delta:.3e}".format(
                group=group,
                r=rec["rewire_fraction"],
                var=rec["variance"],
                mad=rec["mad_to_0_5"],
                ext=rec["extreme_ratio"],
                strong=rec["strong_ratio"],
                mid=rec["moderate_neutral_ratio"],
                cross=rec["cross_camp_edge_ratio"],
                steps=rec["steps"],
                delta=rec["max_delta"],
            )
        )

    print("\n口径检查（应接近 1.000）：")
    for group in order:
        rec = results[group]
        total_share = rec["extreme_ratio"] + rec["strong_ratio"] + rec["moderate_neutral_ratio"]
        print("{}: Extreme + Strong + ModerateNeutral = {:.6f}".format(group, total_share))


if __name__ == "__main__":
    main()
