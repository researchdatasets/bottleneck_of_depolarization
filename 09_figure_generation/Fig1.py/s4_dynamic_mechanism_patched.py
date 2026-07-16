# -*- coding: utf-8 -*-
"""
本版本在你现有 S4 代码基础上做“补丁式增量修改”，不改 F0、S0、S1、S2、S3，
也不推翻已有主流程、绘图风格和文件输出框架；仅针对 S4 补齐动态机制统计与导出。

本次补齐的核心机制统计包括：
1. actual_touched_count：整个模拟过程中成功触达事件总数；
2. group_unique_touched_ratio：固定高危候选集中至少被成功触达一次的候选个体占比；
3. mean_reference_shift：候选集整体平均参考项偏移（未被触达者按 0 计入平均）。

实现原则
------------------------------------------------
1. 保留共同 F0 -> S0 主流程，不改动 F0、S0 的生成逻辑；
2. 仅在 S4 内恢复“触达 + 参考项更新 + 外部中立暴露”的动态机制；
3. 保留固定高危候选集、low / mid / high 分层、warm-up、逐轮导出、主图导出；
4. 不新增花哨依赖，只使用项目已有常见依赖；
5. 在原有 s4_mechanism_summary.csv、s4_round_level_trace.csv、s4_candidate_panel_long.csv
   的基础上统一字段口径，不并行保留两套冲突统计。

默认输出目录：
   ./s4_exposure_outputs/
图片输出目录：
   ./s4_exposure_outputs/figures/
"""

import csv
import json
import os
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

try:
    import pandas as pd
except Exception:
    pd = None


# ================================
# Matplotlib 字体配置（尽量自动选中文字体）
# ================================
def configure_matplotlib_fonts():
    candidates = [
        "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti TC",
        "Noto Sans CJK SC", "Noto Sans CJK TC", "Arial Unicode MS"
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# Stage A：增强版群体极化模型（F0） —— 保持原逻辑
# ============================================================
def enhanced_polarization_model(seed=42):
    """
    增强极化模型 - 少量中立顽固者 + 吸引/排斥 + 边界控制
    使用局部 RNG（RandomState(seed)），确保 F0 每次输出完全一致。

    返回：
      s_i: 初始固有意见
      z:   演化后的极化输出（作为 Stage B 的输入 z_pre）
      stubborn_mask: 中立顽固者掩码
    """
    rng = np.random.RandomState(seed)
    N = 1000

    print("=" * 60)
    print("   增强极化模型 F0 - 少量中立顽固者 + 统一容忍度（调参版）")
    print("=" * 60)

    s_i = rng.normal(0.5, 0.2, N)
    s_i = np.clip(s_i, 0, 1)

    num_stubborn_neutral = 40
    stubborn_indices = rng.choice(N, num_stubborn_neutral, replace=False)
    stubborn_mask = np.zeros(N, dtype=bool)
    stubborn_mask[stubborn_indices] = True
    s_i[stubborn_mask] = rng.uniform(0.45, 0.55, size=num_stubborn_neutral)

    z = s_i.copy()

    E = 0.12
    T_global = 0.17
    R_attraction = 0.13
    R_repulsion = 0.40
    P_self_interest = 0.08

    R_attraction_stubborn = 0.02
    R_repulsion_stubborn = 0.02

    print("核心参数设置:")
    print(f"  - 统一容忍度 T_global={T_global}")
    print(f"  - 吸引响应度 R_attraction={R_attraction}")
    print(f"  - 排斥响应度 R_repulsion={R_repulsion}")
    print(f"  - 经济自利益 P={P_self_interest}")
    print(f"  - 中立顽固者数量: {num_stubborn_neutral} 个")

    interaction_count = {'attraction': 0, 'repulsion': 0}
    moderate_promotion = 0.9
    convergence_count = 0

    def snapshot():
        extreme = (np.sum(z < 0.2) + np.sum(z > 0.8)) / N
        moderate = (np.sum((z >= 0.2) & (z < 0.4)) + np.sum((z > 0.6) & (z <= 0.8))) / N
        neutral = np.sum((z >= 0.4) & (z <= 0.6)) / N
        return float(np.var(z)), float(extreme), float(moderate), float(neutral)

    for step in range(1_000_000):
        i, j = rng.choice(N, 2, replace=False)
        d = abs(z[i] - z[j])
        is_stubborn = stubborn_mask[i]

        if step % 20000 == 0:
            var, extreme, moderate, neutral = snapshot()

            target_extreme = 0.35
            target_moderate = 0.40
            target_neutral = 0.05
            deviation = (
                abs(extreme - target_extreme) +
                abs(moderate - target_moderate) +
                abs(neutral - target_neutral)
            ) / 3

            if moderate < 0.30:
                moderate_promotion = min(1.3, moderate_promotion + 0.08)
            elif moderate > 0.50:
                moderate_promotion = max(0.6, moderate_promotion - 0.10)

            if deviation < 0.08:
                convergence_count += 1
            else:
                convergence_count = 0

            if convergence_count >= 3 and step > 300000:
                print(f"F0 提前收敛于第 {step} 步")
                break

            if step % 100000 == 0:
                print(
                    f"F0 进度: {step / 10000:.0f} 万步 | 方差: {var:.4f} | "
                    f"极端: {extreme * 100:.1f}% | 温和: {moderate * 100:.1f}% | 中立: {neutral * 100:.1f}%"
                )
                print(f"  当前 moderate_promotion = {moderate_promotion:.2f}")

        if rng.rand() < P_self_interest:
            if is_stubborn:
                target = 0.5 + rng.normal(0, 0.02)
            else:
                if z[i] < 0.3:
                    if z[i] < 0.15:
                        target = 0.25 + rng.normal(0, 0.08)
                    else:
                        target = 0.30 + rng.normal(0, 0.05)
                elif z[i] > 0.7:
                    if z[i] > 0.85:
                        target = 0.75 + rng.normal(0, 0.08)
                    else:
                        target = 0.70 + rng.normal(0, 0.05)
                else:
                    r = rng.rand()
                    if r < 0.4:
                        target = (0.35 if z[i] < 0.5 else 0.65) + rng.normal(0, 0.06)
                    elif r < 0.8:
                        target = z[i]
                    else:
                        target = (0.20 if z[i] < 0.5 else 0.80) + rng.normal(0, 0.05)

            delta = (R_attraction_stubborn if is_stubborn else R_attraction) * (target - z[i]) * 0.8
            z[i] = np.clip(z[i] + delta, 0, 1)
            continue

        interaction_prob = (0.5) ** (d / E)
        if rng.rand() < interaction_prob:
            if is_stubborn:
                R_attr = R_attraction_stubborn
                R_rep = R_repulsion_stubborn
            else:
                R_attr = R_attraction
                R_rep = R_repulsion

            if d <= T_global:
                interaction_count['attraction'] += 1
                delta = R_attr * (z[j] - z[i]) * (moderate_promotion if not is_stubborn else 1.0)
                z[i] = np.clip(z[i] + delta, 0, 1)
            else:
                interaction_count['repulsion'] += 1
                base_repulsion = R_rep * d
                repulsion_strength = base_repulsion * (1.3 if (0.4 < z[i] < 0.6 and not is_stubborn) else 1.0)

                delta = -repulsion_strength if (z[j] > z[i]) else repulsion_strength
                z[i] = np.clip(z[i] + delta, 0, 1)

                if (not is_stubborn) and (
                    (0.25 <= z[i] <= 0.35) or (0.65 <= z[i] <= 0.75)
                ) and rng.rand() < 0.25:
                    z[i] = 0.30 if (0.25 <= z[i] <= 0.35) else 0.70

        boundary_prob = 0.20
        if not is_stubborn:
            if z[i] < 0.15 and rng.rand() < boundary_prob:
                z[i] = np.clip(z[i] + min(0.08, 0.23 - z[i]), 0, 1)
            elif z[i] > 0.85 and rng.rand() < boundary_prob:
                z[i] = np.clip(z[i] - min(0.08, z[i] - 0.77), 0, 1)
            elif 0.4 <= z[i] <= 0.6 and rng.rand() < 0.15:
                z[i] = (
                    np.clip(z[i] - 0.15, 0.2, 0.4)
                    if rng.rand() < 0.5
                    else np.clip(z[i] + 0.15, 0.6, 0.8)
                )
        else:
            if 0.4 <= z[i] <= 0.6 and rng.rand() < 0.1:
                z[i] = 0.5 + rng.normal(0, 0.02)
            if z[i] < 0.4:
                z[i] = min(0.4, z[i] + 0.02)
            elif z[i] > 0.6:
                z[i] = max(0.6, z[i] - 0.02)

    total_interactions = interaction_count['attraction'] + interaction_count['repulsion']
    if total_interactions > 0:
        attraction_ratio = interaction_count['attraction'] / total_interactions
        repulsion_ratio = interaction_count['repulsion'] / total_interactions
        print(f"\nF0 交互统计: 吸引 {attraction_ratio * 100:.1f}% vs 排斥 {repulsion_ratio * 100:.1f}%")
        if attraction_ratio > 0:
            print(f"F0 排斥/吸引比率: {repulsion_ratio / attraction_ratio:.2f}")

    return s_i, z, stubborn_mask


# ============================================================
# Stage B：WS 网络（不依赖 networkx）
# ============================================================
def watts_strogatz_neighbors(N, k, p_rewire, seed=123):
    """生成 Watts–Strogatz 小世界网络邻接表。k 必须为偶数。"""
    assert k % 2 == 0, "k 必须为偶数"
    rng = np.random.default_rng(seed)
    neighbors = [set() for _ in range(N)]
    half = k // 2

    for i in range(N):
        for d in range(1, half + 1):
            j = (i + d) % N
            neighbors[i].add(j)
            neighbors[j].add(i)

    for i in range(N):
        for d in range(1, half + 1):
            j = (i + d) % N
            if rng.random() < p_rewire:
                if j in neighbors[i]:
                    neighbors[i].remove(j)
                if i in neighbors[j]:
                    neighbors[j].remove(i)

                forbidden = neighbors[i] | {i}
                candidates = np.array([x for x in range(N) if x not in forbidden], dtype=int)
                if candidates.size == 0:
                    neighbors[i].add(j)
                    neighbors[j].add(i)
                    continue
                new_j = int(rng.choice(candidates))
                neighbors[i].add(new_j)
                neighbors[new_j].add(i)
    return neighbors


# ============================================================
# S0：标准 FJ（收敛） —— 不改原规则
# ============================================================
def fj_update_to_convergence(
    s_init,
    neighbors,
    stubborn_mask,
    self_weight_normal=150.0,
    self_weight_stubborn=300.0,
    neighbor_weight=0.5,
    max_steps=100,
    tol=1e-6,
):
    """标准 FJ 同步更新，迭代至收敛。"""
    N = len(s_init)
    s = np.asarray(s_init, dtype=float)
    z = s.copy()
    w_self = np.where(stubborn_mask, self_weight_stubborn, self_weight_normal).astype(float)

    for step in range(1, max_steps + 1):
        z_new = z.copy()
        max_delta = 0.0
        for i in range(N):
            neigh = neighbors[i]
            if not neigh:
                z_new[i] = s[i]
                continue
            neigh_sum = neighbor_weight * np.sum(z[list(neigh)])
            denom = w_self[i] + neighbor_weight * len(neigh)
            z_new[i] = (w_self[i] * s[i] + neigh_sum) / denom

            delta = abs(z_new[i] - z[i])
            if delta > max_delta:
                max_delta = delta

        z = np.clip(z_new, 0.0, 1.0)
        if max_delta < tol:
            return z, step, max_delta, w_self

    return z, max_steps, max_delta, w_self


# ============================================================
# 统一指标口径：三类比例严格互斥
# ============================================================
def compute_mutually_exclusive_ratios(x):
    """
    统一口径（与 S1 / S2 / S3 对齐）：
    - Extreme: x < 0.2 or x > 0.8
    - ModerateNeutral: 0.4 <= x <= 0.6
    - Strong: 其余，即 0.2 <= x < 0.4 or 0.6 < x <= 0.8
    """
    x = np.asarray(x, dtype=float)

    extreme_mask = (x < 0.2) | (x > 0.8)
    moderate_neutral_mask = (x >= 0.4) & (x <= 0.6)
    strong_mask = ((x >= 0.2) & (x < 0.4)) | ((x > 0.6) & (x <= 0.8))

    extreme_ratio = float(np.mean(extreme_mask))
    strong_ratio = float(np.mean(strong_mask))
    moderate_neutral_ratio = float(np.mean(moderate_neutral_mask))
    ratio_sum_check = float(extreme_ratio + strong_ratio + moderate_neutral_ratio)

    return {
        "extreme_ratio": extreme_ratio,
        "strong_ratio": strong_ratio,
        "moderate_neutral_ratio": moderate_neutral_ratio,
        "ratio_sum_check": ratio_sum_check,
    }


def compute_disagreement(x, neighbors):
    """基于无向边的平均意见差异。"""
    x = np.asarray(x, dtype=float)
    diffs = []
    for i, neigh in enumerate(neighbors):
        for j in neigh:
            if j > i:
                diffs.append(abs(float(x[i]) - float(x[j])))
    if not diffs:
        return 0.0
    return float(np.mean(diffs))


def compute_metrics_consistent(x, neighbors=None):
    """统一输出核心指标。"""
    x = np.asarray(x, dtype=float)
    ratios = compute_mutually_exclusive_ratios(x)
    out = {
        "variance": float(np.var(x)),
        "mean_opinion": float(np.mean(x)),
        "std_opinion": float(np.std(x)),
        **ratios,
    }
    if neighbors is not None:
        out["disagreement"] = compute_disagreement(x, neighbors)
    return out


# 兼容旧调用名，避免漏改
def compute_metrics(x, neighbors=None):
    return compute_metrics_consistent(x, neighbors=neighbors)


def analyze_metrics_only(group_label, z_post, neighbors=None):
    metrics = compute_metrics_consistent(z_post, neighbors=neighbors)
    return {
        "group": group_label,
        "variance": metrics["variance"],
        "disagreement": metrics.get("disagreement", 0.0),
        "extreme_ratio": metrics["extreme_ratio"],
        "strong_ratio": metrics["strong_ratio"],
        "moderate_neutral_ratio": metrics["moderate_neutral_ratio"],
        "ratio_sum_check": metrics["ratio_sum_check"],
        "mean_opinion": metrics["mean_opinion"],
        "std_opinion": metrics["std_opinion"],
    }


# ============================================================
# 工具函数
# ============================================================
def schedule_linear(t, t_warm, x_max):
    if t_warm <= 0:
        return float(x_max)
    return float(x_max) * min(1.0, t / float(t_warm))


def json_dumps_compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def ensure_output_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def reset_csv_file(filepath, fieldnames):
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()


def append_csv_row(filepath, fieldnames, row_dict):
    with open(filepath, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row_dict)


def save_table(rows, filepath):
    if pd is not None:
        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False, encoding="utf-8-sig")
        return df
    if not rows:
        with open(filepath, "w", encoding="utf-8-sig") as f:
            f.write("")
        return None
    fieldnames = list(rows[0].keys())
    reset_csv_file(filepath, fieldnames)
    for row in rows:
        append_csv_row(filepath, fieldnames, row)
    return None


def print_table_like(rows, title=None):
    if title:
        print(f"\n{title}")
    if not rows:
        print("(空)")
        return
    if pd is not None:
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        return
    fieldnames = list(rows[0].keys())
    print("\t".join(fieldnames))
    for row in rows:
        print("\t".join(str(row.get(k, "")) for k in fieldnames))


def save_figure(fig, filepath, dpi=300):
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return filepath


def _rows_to_dataframe_or_list(rows):
    if pd is not None and not isinstance(rows, pd.DataFrame):
        return pd.DataFrame(rows)
    return rows



def _load_round_trace(round_trace_path):
    if pd is not None:
        return pd.read_csv(round_trace_path)

    rows = []
    with open(round_trace_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "group": row["group"],
                "round": int(row["round"]),
                "touched_count": int(row["touched_count"]),
                "cumulative_touch_count": int(row["cumulative_touch_count"]),
                "unique_touched_count_so_far": int(row["unique_touched_count_so_far"]),
                "group_unique_touched_ratio": float(row["group_unique_touched_ratio"]),
                "mean_reference_shift_so_far": float(row["mean_reference_shift_so_far"]),
            })
    return rows


# ============================================================
# S4 绘图函数
# ============================================================
S4_GROUP_COLORS = {
    "S0": "#4C78A8",
    "S4-low": "#F58518",
    "S4-mid": "#54A24B",
    "S4-high": "#E45756",
}

S4_COMPOSITION_COLORS = {
    "Extreme": "#E45756",
    "Strong": "#F2CF5B",
    "ModerateNeutral": "#72B7B2",
}

# Figure S11 presentation parameters copied from Figure S1.
FIGURE_S11_KDE_BANDWIDTH = 0.045
FIGURE_S11_COLORS = {
    "S0": "#1F77B4",
    "S4-low": "#FF7F0E",
    "S4-mid": "#2CA02C",
    "S4-high": "#D62728",
}
FIGURE_S11_LINE_STYLES = {
    "S0": "-",
    "S4-low": "--",
    "S4-mid": "-.",
    "S4-high": ":",
}
FIGURE_S11_LABELS = {
    "S0": "S0",
    "S4-low": "S4-low",
    "S4-mid": "S4-medium",
    "S4-high": "S4-high",
}


def plot_s4_distribution_compare_legacy(z_s0, s4_results, figures_dir, bins=20):
    """图1：S0 / S4-low / S4-mid / S4-high 终态意见分布对比。"""
    figures_dir = ensure_output_dir(figures_dir)
    save_path = os.path.join(figures_dir, "fig_s4_distribution_compare.png")

    group_data = [
        ("S0", np.asarray(z_s0, dtype=float)),
        ("S4-low", np.asarray(s4_results["S4-low"]["final_z"], dtype=float)),
        ("S4-mid", np.asarray(s4_results["S4-mid"]["final_z"], dtype=float)),
        ("S4-high", np.asarray(s4_results["S4-high"]["final_z"], dtype=float)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    axes = axes.flatten()
    bin_edges = np.linspace(0.0, 1.0, bins + 1)

    for ax, (label, values) in zip(axes, group_data):
        color = S4_GROUP_COLORS.get(label, "#4C78A8")
        ax.hist(
            values,
            bins=bin_edges,
            density=True,
            color=color,
            edgecolor="white",
            linewidth=0.9,
            alpha=0.88,
        )
        ax.set_title(label)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Opinion value")
        ax.set_ylabel("Density")
        ax.grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.35)
        for vline in (0.2, 0.4, 0.6, 0.8):
            ax.axvline(vline, linestyle=":", linewidth=0.9, color="#7F7F7F", alpha=0.7)

    fig.suptitle("S4 distribution comparison across exposure levels", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return save_figure(fig, save_path)



def manual_gaussian_kde(sample, grid, bandwidth=FIGURE_S11_KDE_BANDWIDTH):
    """Return the fixed-bandwidth Gaussian KDE used for Figure S1."""
    sample = np.clip(np.asarray(sample, dtype=float), 0.0, 1.0)
    grid = np.asarray(grid, dtype=float)
    if bandwidth <= 0:
        raise ValueError("KDE bandwidth must be positive.")
    standardized = (grid[None, :] - sample[:, None]) / float(bandwidth)
    density = np.exp(-0.5 * standardized**2).sum(axis=0)
    return density / (len(sample) * bandwidth * np.sqrt(2.0 * np.pi))


def configure_figure_s11_style():
    """Apply the typography and export settings used for Figure S1."""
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


def plot_s4_distribution_compare(z_s0, s4_results, figures_dir, bins=20):
    """Plot Figure S11 as four smooth density curves on one axis."""
    figures_dir = ensure_output_dir(figures_dir)
    output_stem = os.path.join(figures_dir, "Figure_S11")
    group_data = [
        ("S0", np.asarray(z_s0, dtype=float)),
        ("S4-low", np.asarray(s4_results["S4-low"]["final_z"], dtype=float)),
        ("S4-mid", np.asarray(s4_results["S4-mid"]["final_z"], dtype=float)),
        ("S4-high", np.asarray(s4_results["S4-high"]["final_z"], dtype=float)),
    ]

    original_rc_params = plt.rcParams.copy()
    configure_figure_s11_style()
    x_grid = np.linspace(0.0, 1.0, 600)
    fig, ax = plt.subplots(figsize=(7.1, 4.45), dpi=150)

    for label, values in group_data:
        ax.plot(
            x_grid,
            manual_gaussian_kde(values, x_grid),
            color=FIGURE_S11_COLORS[label],
            linestyle=FIGURE_S11_LINE_STYLES[label],
            linewidth=1.8,
            label=FIGURE_S11_LABELS[label],
        )

    ax.axvline(
        0.5,
        color="#707070",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8,
        zorder=0,
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)
    ax.set_xticks(np.linspace(0.0, 1.0, 6))
    ax.set_xlabel("Opinion")
    ax.set_ylabel("Density")
    ax.grid(True, color="#D9D9D9", linewidth=0.45, alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, handlelength=3.0)
    fig.tight_layout(pad=0.6)

    paths = [output_stem + ".png", output_stem + ".pdf", output_stem + ".svg"]
    fig.savefig(paths[0], dpi=600, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(original_rc_params)
    return paths


def plot_s4_group_composition(core_metrics_rows, figures_dir):
    """图2：S0 / S4-low / S4-mid / S4-high 三类区间占比堆叠柱图。"""
    figures_dir = ensure_output_dir(figures_dir)
    save_path = os.path.join(figures_dir, "fig_s4_group_composition.png")

    group_order = ["S0", "S4-low", "S4-mid", "S4-high"]
    rows_obj = _rows_to_dataframe_or_list(core_metrics_rows)

    if pd is not None and isinstance(rows_obj, pd.DataFrame):
        df = rows_obj.copy()
        df = df[df["group"].isin(group_order)].copy()
        df["group"] = pd.Categorical(df["group"], categories=group_order, ordered=True)
        df = df.sort_values("group")
        extreme = df["extreme_ratio"].astype(float).to_numpy()
        strong = df["strong_ratio"].astype(float).to_numpy()
        moderate = df["moderate_neutral_ratio"].astype(float).to_numpy()
        labels = df["group"].astype(str).tolist()
    else:
        row_map = {row["group"]: row for row in core_metrics_rows if row["group"] in group_order}
        labels = [g for g in group_order if g in row_map]
        extreme = np.array([float(row_map[g]["extreme_ratio"]) for g in labels], dtype=float)
        strong = np.array([float(row_map[g]["strong_ratio"]) for g in labels], dtype=float)
        moderate = np.array([float(row_map[g]["moderate_neutral_ratio"]) for g in labels], dtype=float)

    x = np.arange(len(labels))
    width = 0.62

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(
        x,
        extreme,
        width=width,
        color=S4_COMPOSITION_COLORS["Extreme"],
        edgecolor="white",
        linewidth=0.9,
        label="Extreme",
    )
    ax.bar(
        x,
        strong,
        width=width,
        bottom=extreme,
        color=S4_COMPOSITION_COLORS["Strong"],
        edgecolor="white",
        linewidth=0.9,
        label="Strong",
    )
    ax.bar(
        x,
        moderate,
        width=width,
        bottom=extreme + strong,
        color=S4_COMPOSITION_COLORS["ModerateNeutral"],
        edgecolor="white",
        linewidth=0.9,
        label="ModerateNeutral",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Ratio")
    ax.set_title("S4 group composition across exposure levels")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.35)

    fig.tight_layout()
    return save_figure(fig, save_path)



def plot_s4_mid_migration(z_pre, z_s4_mid, figures_dir):
    """图3：共同初态 z_pre 与 S4-mid 终态之间的迁移散点图。"""
    figures_dir = ensure_output_dir(figures_dir)
    save_path = os.path.join(figures_dir, "fig_s4_mid_migration.png")

    x = np.asarray(z_pre, dtype=float)
    y = np.asarray(z_s4_mid, dtype=float)
    shift = y - x

    fig, ax = plt.subplots(figsize=(7, 7))
    sc = ax.scatter(
        x,
        y,
        c=shift,
        cmap="coolwarm",
        s=14,
        alpha=0.42,
        linewidths=0,
    )
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="#7F7F7F")

    for v in (0.2, 0.4, 0.6, 0.8):
        ax.axvline(v, linestyle=":", linewidth=0.8, color="#B8B8B8")
        ax.axhline(v, linestyle=":", linewidth=0.8, color="#B8B8B8")

    cbar = fig.colorbar(sc, ax=ax, shrink=0.86)
    cbar.set_label("Opinion shift (final - initial)")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Initial opinion (z_pre)")
    ax.set_ylabel("Final opinion (S4-mid)")
    ax.set_title("S4-mid opinion migration")
    ax.set_aspect("equal", adjustable="box")

    fig.tight_layout()
    return save_figure(fig, save_path)




def plot_s4_mechanism_check(round_trace_path, figures_dir):
    """图4：基于逐轮 trace 的机制检验图（累计触达 + 平均参考项偏移）。"""
    figures_dir = ensure_output_dir(figures_dir)
    save_path = os.path.join(figures_dir, "fig_s4_mechanism_check.png")

    trace_data = _load_round_trace(round_trace_path)
    group_order = ["S4-low", "S4-mid", "S4-high"]
    color_map = {
        "S4-low": S4_GROUP_COLORS["S4-low"],
        "S4-mid": S4_GROUP_COLORS["S4-mid"],
        "S4-high": S4_GROUP_COLORS["S4-high"],
    }
    style_map = {"S4-low": "-", "S4-mid": "--", "S4-high": "-."}

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    if pd is not None and isinstance(trace_data, pd.DataFrame):
        df = trace_data.copy()
        for group in group_order:
            sub = df[df["group"] == group].sort_values("round")
            if sub.empty:
                continue
            axes[0].plot(
                sub["round"].to_numpy(),
                sub["cumulative_touch_count"].astype(float).to_numpy(),
                linestyle=style_map[group],
                color=color_map[group],
                linewidth=2.0,
                label=group,
            )
            axes[1].plot(
                sub["round"].to_numpy(),
                sub["mean_reference_shift_so_far"].astype(float).to_numpy(),
                linestyle=style_map[group],
                color=color_map[group],
                linewidth=2.0,
                label=group,
            )
    else:
        grouped = {g: [] for g in group_order}
        for row in trace_data:
            if row["group"] in grouped:
                grouped[row["group"]].append(row)
        for group in group_order:
            sub = sorted(grouped[group], key=lambda r: r["round"])
            if not sub:
                continue
            rounds = [r["round"] for r in sub]
            cumulative_touch_count = [r["cumulative_touch_count"] for r in sub]
            mean_reference_shift_so_far = [r["mean_reference_shift_so_far"] for r in sub]
            axes[0].plot(
                rounds,
                cumulative_touch_count,
                linestyle=style_map[group],
                color=color_map[group],
                linewidth=2.0,
                label=group,
            )
            axes[1].plot(
                rounds,
                mean_reference_shift_so_far,
                linestyle=style_map[group],
                color=color_map[group],
                linewidth=2.0,
                label=group,
            )

    axes[0].set_ylabel("Cumulative touches")
    axes[0].set_title("Mechanism check: cumulative successful touches")
    axes[0].grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.35)
    axes[0].legend(frameon=False)

    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("Mean reference shift")
    axes[1].set_title("Mechanism check: mean reference shift so far")
    axes[1].grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.35)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    return save_figure(fig, save_path)


# ============================================================
# 固定高危候选集：只计算一次，供 low / mid / high 复用
# ============================================================
def build_fixed_high_risk_candidate_set(
    z_pre,
    neighbors,
    stubborn_mask,
    w_self,
    neighbor_weight,
    nudge_fraction=0.60,
    selection_rule_desc=None,
):
    """
    基于共同初态 z_pre + 共同网络 + 共同 stubborn_mask + 共同 FJ 权重，
    构建一次固定高危候选集。

    评分思想沿用当前代码：
      score = extremity * (0.5 + 0.5 * susceptibility)
    """
    z_pre = np.asarray(z_pre, dtype=float)
    N = len(z_pre)
    deg = np.array([len(neighbors[i]) for i in range(N)], dtype=float)
    susceptibility = (deg * neighbor_weight) / (w_self + deg * neighbor_weight + 1e-12)

    extremity0 = np.abs(z_pre - 0.5) / 0.5
    score = extremity0 * (0.5 + 0.5 * susceptibility)
    score = np.asarray(score, dtype=float)

    eligible_mask = ~stubborn_mask
    score[~eligible_mask] = -1.0

    if nudge_fraction <= 0:
        candidate_mask = np.zeros(N, dtype=bool)
    elif nudge_fraction >= 1.0:
        candidate_mask = eligible_mask.copy()
    else:
        k_keep = max(1, int(round(float(nudge_fraction) * N)))
        eligible_ids = np.where(eligible_mask)[0]
        k_keep = min(k_keep, int(eligible_ids.size))
        top_idx = np.argsort(score)[-k_keep:]
        candidate_mask = np.zeros(N, dtype=bool)
        candidate_mask[top_idx] = True
        candidate_mask[stubborn_mask] = False

    candidate_ids = np.where(candidate_mask)[0]
    candidate_scores = score[candidate_ids]

    if selection_rule_desc is None:
        selection_rule_desc = (
            "固定高危候选集：基于共同 z_pre、共同 WS 网络、共同 stubborn_mask 与共同 FJ 权重，"
            "按 extremity × susceptibility 的 top_score 规则选取；"
            "low / mid / high 全部复用同一 candidate_ids，不在组内重复筛选。"
        )

    return {
        "candidate_mask": candidate_mask,
        "candidate_ids": candidate_ids.astype(int).tolist(),
        "candidate_scores": [float(v) for v in candidate_scores.tolist()],
        "candidate_set_size": int(candidate_ids.size),
        "shared_candidate_set_flag": True,
        "selection_rule_desc": selection_rule_desc,
    }



# ============================================================
# S4 导出校验与汇总辅助函数
# ============================================================
def merge_s4_mechanism_with_core(mechanism_rows, core_metric_rows):
    """将 S4 组级机制统计与 final core metrics 合并，便于一张表直接引用。"""
    core_map = {row["group"]: row for row in core_metric_rows}
    merged_rows = []
    for row in mechanism_rows:
        group = row["group"]
        core = core_map.get(group, {})
        merged = dict(row)
        merged["final_variance"] = float(core.get("variance", np.nan))
        merged["final_extreme_ratio"] = float(core.get("extreme_ratio", np.nan))
        merged["final_strong_ratio"] = float(core.get("strong_ratio", np.nan))
        merged["final_moderate_neutral_ratio"] = float(core.get("moderate_neutral_ratio", np.nan))
        merged["final_ratio_sum_check"] = float(core.get("ratio_sum_check", np.nan))
        merged_rows.append(merged)
    return merged_rows


def run_s4_sanity_checks(core_metric_rows, mechanism_rows, expected_groups):
    """
    必做检查：
    1. candidate_set_size > 0
    2. 0 <= group_unique_touched_ratio <= 1
    3. group_unique_touched_count <= candidate_set_size
    4. actual_touched_count >= group_unique_touched_count
    5. mean_reference_shift >= 0
    6. 三类占比之和 = 1（允许极小浮点误差）
    7. low / mid / high 三组都必须导出
    """
    core_map = {row["group"]: row for row in core_metric_rows}
    mechanism_map = {row["group"]: row for row in mechanism_rows}

    missing_core = [g for g in expected_groups if g not in core_map]
    missing_mech = [g for g in expected_groups if g not in mechanism_map]
    if missing_core:
        raise AssertionError(f"S4 核心指标缺组：{missing_core}")
    if missing_mech:
        raise AssertionError(f"S4 机制汇总缺组：{missing_mech}")

    for group in expected_groups:
        mech = mechanism_map[group]
        candidate_set_size = int(mech["candidate_set_size"])
        actual_touched_count = int(mech["actual_touched_count"])
        group_unique_touched_count = int(mech["group_unique_touched_count"])
        group_unique_touched_ratio = float(mech["group_unique_touched_ratio"])
        mean_reference_shift = float(mech["mean_reference_shift"])

        if not (candidate_set_size > 0):
            raise AssertionError(f"{group}: candidate_set_size 必须 > 0")
        if not (-1e-12 <= group_unique_touched_ratio <= 1.0 + 1e-12):
            raise AssertionError(f"{group}: group_unique_touched_ratio 超出 [0,1]")
        if not (group_unique_touched_count <= candidate_set_size):
            raise AssertionError(f"{group}: group_unique_touched_count 不能大于 candidate_set_size")
        if not (actual_touched_count >= group_unique_touched_count):
            raise AssertionError(f"{group}: actual_touched_count 必须 >= group_unique_touched_count")
        if not (mean_reference_shift >= -1e-12):
            raise AssertionError(f"{group}: mean_reference_shift 必须 >= 0")

        core = core_map[group]
        ratio_sum = float(core["extreme_ratio"] + core["strong_ratio"] + core["moderate_neutral_ratio"])
        if abs(ratio_sum - 1.0) > 1e-8:
            raise AssertionError(f"{group}: 三类占比之和不为 1，当前为 {ratio_sum:.12f}")

# ============================================================
# S4：定向动态暴露（固定 220 轮，补齐机制统计导出）
# ============================================================

def fj_update_targeted_external_exposure_fixed220(
    s_init,
    neighbors,
    stubborn_mask,
    self_weight_normal=150.0,
    self_weight_stubborn=300.0,
    neighbor_weight=0.5,
    neutral_value=0.5,
    exposure_lambda_max=0.22,
    exposure_lambda_warmup_steps=60,
    reach_p_max=0.020,
    reach_warmup_steps=60,
    nudge_fraction=0.60,
    nudge_selection="top_score",
    max_steps=220,
    master_seed=20250101,
    seed=None,
    group_label="S4",
    fixed_candidate_mask=None,
    fixed_candidate_ids=None,
    shared_candidate_set_flag=False,
    return_trace=True,
    trace_output_dir=None,
    debug_print_every=0,
):
    """
    S4 机制说明（在原有代码基础上做最小增量修改）：
    1. 保留固定高危候选集与 low / mid / high 三档暴露设定；
    2. 保留 warm-up、触达概率与单次触达强度的原有调度逻辑；
    3. 候选个体被成功触达时：
       - 该轮社会影响项临时混入 neutral_value；
       - 同时将其参考项按递推方式向 neutral_value 调整：
         z_ref_after = (1 - lambda_i_t) * z_ref_before + lambda_i_t * neutral_value
    4. 所有机制统计按候选集口径导出，并显式保留逐轮与个体级原始记录。
    """
    actual_seed = master_seed if seed is None else seed
    rng = np.random.RandomState(actual_seed)

    reference_initial = np.asarray(s_init, dtype=float).copy()
    reference_current = reference_initial.copy()
    current_opinion = reference_initial.copy()
    N = len(reference_initial)

    w_self = np.where(stubborn_mask, self_weight_stubborn, self_weight_normal).astype(float)
    deg = np.array([len(neighbors[i]) for i in range(N)], dtype=float)
    susceptibility = (deg * neighbor_weight) / (w_self + deg * neighbor_weight + 1e-12)

    if fixed_candidate_mask is not None:
        candidate_mask = np.asarray(fixed_candidate_mask, dtype=bool).copy()
    elif fixed_candidate_ids is not None:
        candidate_mask = np.zeros(N, dtype=bool)
        candidate_mask[np.asarray(fixed_candidate_ids, dtype=int)] = True
    else:
        candidate_mask = np.ones(N, dtype=bool)
        candidate_mask[stubborn_mask] = False
        if nudge_fraction <= 0:
            candidate_mask[:] = False
        elif nudge_fraction < 1.0 and nudge_selection == "top_score":
            extremity0 = np.abs(reference_initial - 0.5) / 0.5
            score = extremity0 * (0.5 + 0.5 * susceptibility)
            score[stubborn_mask] = -1.0
            k_keep = max(1, int(round(float(nudge_fraction) * N)))
            eligible_ids = np.where(~stubborn_mask)[0]
            k_keep = min(k_keep, eligible_ids.size)
            top_idx = np.argsort(score)[-k_keep:]
            tmp = np.zeros(N, dtype=bool)
            tmp[top_idx] = True
            tmp[stubborn_mask] = False
            candidate_mask = tmp

    candidate_mask = candidate_mask & (~stubborn_mask)
    candidate_ids = np.where(candidate_mask)[0]
    candidate_set_size = int(candidate_ids.size)
    if candidate_set_size <= 0:
        raise AssertionError(f"{group_label}: candidate_set_size 必须 > 0")

    candidate_pos = -np.ones(N, dtype=int)
    candidate_pos[candidate_ids] = np.arange(candidate_set_size, dtype=int)

    candidate_touch_counts = np.zeros(candidate_set_size, dtype=int)
    ever_touched_mask = np.zeros(candidate_set_size, dtype=bool)
    lambda_sum_by_target = np.zeros(candidate_set_size, dtype=float)

    round_trace_records = [] if (return_trace and trace_output_dir is None) else None
    candidate_panel_records = [] if (return_trace and trace_output_dir is None) else None

    round_trace_path = None
    candidate_panel_path = None

    round_trace_fieldnames = [
        "group", "round",
        "touched_count",
        "cumulative_touch_count",
        "unique_touched_count_so_far",
        "group_unique_touched_ratio",
        "mean_reference_shift_so_far",
        "touched_only_mean_reference_shift_so_far",
        "touched_ratio",
        "mean_lambda_when_touched",
        "variance", "disagreement",
        "extreme_ratio", "strong_ratio", "moderate_neutral_ratio",
    ]
    candidate_panel_fieldnames = [
        "group", "candidate_id", "round",
        "touched_flag",
        "cumulative_touches_for_candidate",
        "z_ref_initial", "z_ref_before", "z_ref_after",
        "reference_shift_from_initial",
        "lambda_this_round",
        "opinion_before", "opinion_after", "opinion_change",
    ]

    if trace_output_dir is not None:
        ensure_output_dir(trace_output_dir)
        round_trace_path = os.path.join(trace_output_dir, "s4_round_level_trace.csv")
        candidate_panel_path = os.path.join(trace_output_dir, "s4_candidate_panel_long.csv")
        if not os.path.exists(round_trace_path):
            reset_csv_file(round_trace_path, round_trace_fieldnames)
        if not os.path.exists(candidate_panel_path):
            reset_csv_file(candidate_panel_path, candidate_panel_fieldnames)

    last_max_delta = 0.0

    for round_idx in range(1, max_steps + 1):
        opinion_before_round = current_opinion.copy()
        reference_before_round = reference_current.copy()
        reference_after_round = reference_current.copy()
        opinion_after_round = current_opinion.copy()
        max_delta = 0.0

        reach_p_t = schedule_linear(round_idx, reach_warmup_steps, reach_p_max)
        lambda_base_t = schedule_linear(round_idx, exposure_lambda_warmup_steps, exposure_lambda_max)

        touched_this_round = np.zeros(candidate_set_size, dtype=bool)
        lambda_this_round = np.zeros(candidate_set_size, dtype=float)

        for i in range(N):
            neigh = neighbors[i]
            di = len(neigh)

            if di > 0:
                social_term = float(np.mean(current_opinion[list(neigh)]))
                self_share = float(w_self[i] / (w_self[i] + neighbor_weight * di))
            else:
                social_term = float(current_opinion[i])
                self_share = 1.0

            exposed = False
            lambda_i_t = 0.0

            if candidate_mask[i]:
                opinion_i = float(current_opinion[i])
                extremity = abs(opinion_i - 0.5) / 0.5
                extremity = float(np.clip(extremity, 0.0, 1.0))

                p_i = reach_p_t * (0.55 + 0.45 * extremity)
                p_i = float(np.clip(p_i, 0.0, 1.0))

                if rng.rand() < p_i:
                    exposed = True
                    lambda_i_t = lambda_base_t * (0.55 + 0.45 * extremity) * (0.70 + 0.30 * float(susceptibility[i]))
                    lambda_i_t = float(np.clip(lambda_i_t, 0.0, 0.95))

                    z_ref_before_i = float(reference_before_round[i])
                    z_ref_after_i = (1.0 - lambda_i_t) * z_ref_before_i + lambda_i_t * float(neutral_value)
                    reference_after_round[i] = float(np.clip(z_ref_after_i, 0.0, 1.0))

                    local_pos = candidate_pos[i]
                    if local_pos >= 0:
                        touched_this_round[local_pos] = True
                        lambda_this_round[local_pos] = lambda_i_t
                        candidate_touch_counts[local_pos] += 1
                        ever_touched_mask[local_pos] = True
                        lambda_sum_by_target[local_pos] += lambda_i_t

            if exposed and di > 0:
                social_term = (1.0 - lambda_i_t) * social_term + lambda_i_t * float(neutral_value)

            if di > 0:
                opinion_after_round[i] = self_share * reference_after_round[i] + (1.0 - self_share) * social_term
            else:
                opinion_after_round[i] = reference_after_round[i]

            delta = abs(opinion_after_round[i] - current_opinion[i])
            if delta > max_delta:
                max_delta = delta

        reference_current = np.clip(reference_after_round, 0.0, 1.0)
        current_opinion = np.clip(opinion_after_round, 0.0, 1.0)
        last_max_delta = max_delta

        metrics_now = compute_metrics_consistent(current_opinion, neighbors=neighbors)
        touched_count = int(touched_this_round.sum())
        touched_ratio = float(touched_count / candidate_set_size)
        cumulative_touch_count = int(candidate_touch_counts.sum())
        unique_touched_count_so_far = int(ever_touched_mask.sum())
        group_unique_touched_ratio = float(unique_touched_count_so_far / candidate_set_size)

        reference_shift_vector = np.abs(reference_current[candidate_ids] - reference_initial[candidate_ids])
        mean_reference_shift_so_far = float(np.mean(reference_shift_vector))
        if unique_touched_count_so_far > 0:
            touched_only_mean_reference_shift_so_far = float(np.mean(reference_shift_vector[ever_touched_mask]))
        else:
            touched_only_mean_reference_shift_so_far = 0.0
        mean_lambda_when_touched = float(np.mean(lambda_this_round[touched_this_round])) if touched_count > 0 else 0.0

        round_row = {
            "group": group_label,
            "round": int(round_idx),
            "touched_count": touched_count,
            "cumulative_touch_count": cumulative_touch_count,
            "unique_touched_count_so_far": unique_touched_count_so_far,
            "group_unique_touched_ratio": group_unique_touched_ratio,
            "mean_reference_shift_so_far": mean_reference_shift_so_far,
            "touched_only_mean_reference_shift_so_far": touched_only_mean_reference_shift_so_far,
            "touched_ratio": touched_ratio,
            "mean_lambda_when_touched": mean_lambda_when_touched,
            "variance": float(metrics_now["variance"]),
            "disagreement": float(metrics_now.get("disagreement", 0.0)),
            "extreme_ratio": float(metrics_now["extreme_ratio"]),
            "strong_ratio": float(metrics_now["strong_ratio"]),
            "moderate_neutral_ratio": float(metrics_now["moderate_neutral_ratio"]),
        }

        if round_trace_records is not None:
            round_trace_records.append(round_row)
        elif round_trace_path is not None:
            append_csv_row(round_trace_path, round_trace_fieldnames, round_row)

        for local_pos, cid in enumerate(candidate_ids):
            z_ref_initial = float(reference_initial[cid])
            z_ref_before = float(reference_before_round[cid])
            z_ref_after = float(reference_current[cid])
            opinion_before = float(opinion_before_round[cid])
            opinion_after = float(current_opinion[cid])
            panel_row = {
                "group": group_label,
                "candidate_id": int(cid),
                "round": int(round_idx),
                "touched_flag": int(touched_this_round[local_pos]),
                "cumulative_touches_for_candidate": int(candidate_touch_counts[local_pos]),
                "z_ref_initial": z_ref_initial,
                "z_ref_before": z_ref_before,
                "z_ref_after": z_ref_after,
                "reference_shift_from_initial": float(abs(z_ref_after - z_ref_initial)),
                "lambda_this_round": float(lambda_this_round[local_pos]),
                "opinion_before": opinion_before,
                "opinion_after": opinion_after,
                "opinion_change": float(opinion_after - opinion_before),
            }
            if candidate_panel_records is not None:
                candidate_panel_records.append(panel_row)
            elif candidate_panel_path is not None:
                append_csv_row(candidate_panel_path, candidate_panel_fieldnames, panel_row)

        if debug_print_every and (round_idx % int(debug_print_every) == 0):
            print(
                f"[{group_label}] round={round_idx:3d} | "
                f"reach_p_t={reach_p_t:.4f} | lambda_base_t={lambda_base_t:.4f} | "
                f"touched={touched_count:4d} | cum_touch={cumulative_touch_count:5d} | "
                f"unique_touched={unique_touched_count_so_far:4d} | "
                f"mean_ref_shift={mean_reference_shift_so_far:.6f} | "
                f"max_delta={max_delta:.3e}"
            )

    reference_shift_vector = np.abs(reference_current[candidate_ids] - reference_initial[candidate_ids])
    actual_touched_count = int(candidate_touch_counts.sum())
    group_unique_touched_count = int(ever_touched_mask.sum())
    group_unique_touched_ratio = float(group_unique_touched_count / candidate_set_size)
    mean_reference_shift = float(np.mean(reference_shift_vector))
    touched_only_mean_reference_shift = float(np.mean(reference_shift_vector[ever_touched_mask])) if group_unique_touched_count > 0 else 0.0

    total_touch_opportunities = max(candidate_set_size * max_steps, 1)
    actual_touched_ratio = float(actual_touched_count / total_touch_opportunities)

    candidate_final_metrics = compute_metrics_consistent(current_opinion[candidate_ids], neighbors=None)
    high_risk_group_metrics = {
        "group_internal_variance": float(candidate_final_metrics["variance"]),
        "group_extreme_ratio": float(candidate_final_metrics["extreme_ratio"]),
        "group_strong_ratio": float(candidate_final_metrics["strong_ratio"]),
        "group_moderate_neutral_ratio": float(candidate_final_metrics["moderate_neutral_ratio"]),
    }

    mechanism_summary = {
        "group": group_label,
        "candidate_set_size": candidate_set_size,
        "candidate_ids": json_dumps_compact([int(v) for v in candidate_ids.tolist()]),
        "actual_touched_count": actual_touched_count,
        "actual_touched_ratio": actual_touched_ratio,
        "cumulative_touch_count": actual_touched_count,
        "group_unique_touched_count": group_unique_touched_count,
        "group_unique_touched_ratio": group_unique_touched_ratio,
        "mean_reference_shift": mean_reference_shift,
        "touched_only_mean_reference_shift": touched_only_mean_reference_shift,
        "mean_touch_per_target": float(np.mean(candidate_touch_counts)),
        "mean_lambda_when_touched": float(np.sum(lambda_sum_by_target) / max(actual_touched_count, 1)),
        "high_risk_group_metrics": json_dumps_compact(high_risk_group_metrics),
        "shared_candidate_set_flag": bool(shared_candidate_set_flag),
        "last_max_delta": float(last_max_delta),
    }

    # 组内最低限度 sanity check
    if not (0.0 <= mechanism_summary["group_unique_touched_ratio"] <= 1.0):
        raise AssertionError(f"{group_label}: group_unique_touched_ratio 超出 [0,1]")
    if not (mechanism_summary["group_unique_touched_count"] <= mechanism_summary["candidate_set_size"]):
        raise AssertionError(f"{group_label}: group_unique_touched_count 不能大于 candidate_set_size")
    if not (mechanism_summary["actual_touched_count"] >= mechanism_summary["group_unique_touched_count"]):
        raise AssertionError(f"{group_label}: actual_touched_count 必须 >= group_unique_touched_count")
    if not (mechanism_summary["mean_reference_shift"] >= -1e-12):
        raise AssertionError(f"{group_label}: mean_reference_shift 必须 >= 0")

    result = {
        "final_z": current_opinion,
        "final_reference": reference_current,
        "reference_initial": reference_initial,
        "steps": int(max_steps),
        "last_max_delta": float(last_max_delta),
        "w_self": w_self,
        "mechanism_summary": mechanism_summary,
        "round_trace": round_trace_records,
        "candidate_panel": candidate_panel_records,
        "round_trace_path": round_trace_path,
        "candidate_panel_path": candidate_panel_path,
    }
    return result


# ============================================================
# 主程序
# ============================================================

def main():
    configure_matplotlib_fonts()

    output_dir = ensure_output_dir("s4_exposure_outputs")
    figures_dir = ensure_output_dir(os.path.join(output_dir, "figures"))

    core_metrics_path = os.path.join(output_dir, "s4_core_metrics.csv")
    mechanism_summary_path = os.path.join(output_dir, "s4_mechanism_summary.csv")
    round_trace_path = os.path.join(output_dir, "s4_round_level_trace.csv")
    candidate_panel_path = os.path.join(output_dir, "s4_candidate_panel_long.csv")
    candidate_set_json_path = os.path.join(output_dir, "s4_candidate_set.json")

    reset_csv_file(round_trace_path, [
        "group", "round",
        "touched_count",
        "cumulative_touch_count",
        "unique_touched_count_so_far",
        "group_unique_touched_ratio",
        "mean_reference_shift_so_far",
        "touched_only_mean_reference_shift_so_far",
        "touched_ratio",
        "mean_lambda_when_touched",
        "variance", "disagreement",
        "extreme_ratio", "strong_ratio", "moderate_neutral_ratio",
    ])
    reset_csv_file(candidate_panel_path, [
        "group", "candidate_id", "round",
        "touched_flag",
        "cumulative_touches_for_candidate",
        "z_ref_initial", "z_ref_before", "z_ref_after",
        "reference_shift_from_initial",
        "lambda_this_round",
        "opinion_before", "opinion_after", "opinion_change",
    ])

    # ---------------- 1) F0：共同极化初态 ----------------
    _, z_pre, stubborn_mask = enhanced_polarization_model(seed=42)
    N = len(z_pre)

    # ---------------- 2) 共同 WS 网络 ----------------
    neighbors_ws = watts_strogatz_neighbors(N, k=10, p_rewire=0.1, seed=123)

    # ---------------- 3) 共同 FJ 参数 ----------------
    self_weight_normal = 150.0
    self_weight_stubborn = 300.0
    neighbor_weight = 0.5

    # ---------------- 4) S0 控制组 ----------------
    print("\n进入 S0：FJ 控制组基线...")
    z_s0, steps_s0, max_delta_s0, w_self_s0 = fj_update_to_convergence(
        s_init=z_pre,
        neighbors=neighbors_ws,
        stubborn_mask=stubborn_mask,
        self_weight_normal=self_weight_normal,
        self_weight_stubborn=self_weight_stubborn,
        neighbor_weight=neighbor_weight,
        max_steps=100,
        tol=1e-6,
    )
    print(f"FJ S0 收敛：step = {steps_s0}, max_delta = {max_delta_s0:.6g}")

    # ---------------- 5) 固定高危候选集（只算一次） ----------------
    fixed_candidate_set = build_fixed_high_risk_candidate_set(
        z_pre=z_pre,
        neighbors=neighbors_ws,
        stubborn_mask=stubborn_mask,
        w_self=w_self_s0,
        neighbor_weight=neighbor_weight,
        nudge_fraction=0.60,
    )

    with open(candidate_set_json_path, "w", encoding="utf-8-sig") as f:
        json.dump(
            {
                "candidate_ids": fixed_candidate_set["candidate_ids"],
                "candidate_scores": fixed_candidate_set["candidate_scores"],
                "candidate_set_size": fixed_candidate_set["candidate_set_size"],
                "shared_candidate_set_flag": fixed_candidate_set["shared_candidate_set_flag"],
                "selection_rule_desc": fixed_candidate_set["selection_rule_desc"],
                "s4_mode": "dynamic_reference_targeted_external_exposure",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n固定高危候选集已构建：")
    print(f"  - candidate_set_size = {fixed_candidate_set['candidate_set_size']}")
    print(f"  - shared_candidate_set_flag = {fixed_candidate_set['shared_candidate_set_flag']}")
    print("  - low / mid / high 将复用同一 candidate_ids")

    # ---------------- 6) S4 暴露度分组：保持原有三档设置 ----------------
    exposure_configs = [
        {"group": "S4-low", "reach_p_max": 0.010},
        {"group": "S4-mid", "reach_p_max": 0.020},
        {"group": "S4-high", "reach_p_max": 0.040},
    ]

    s4_common_params = dict(
        self_weight_normal=self_weight_normal,
        self_weight_stubborn=self_weight_stubborn,
        neighbor_weight=neighbor_weight,
        neutral_value=0.5,
        exposure_lambda_max=0.22,
        exposure_lambda_warmup_steps=60,
        reach_warmup_steps=60,
        nudge_fraction=0.60,
        nudge_selection="top_score",
        max_steps=220,
        master_seed=20250101,
        fixed_candidate_mask=np.asarray(fixed_candidate_set["candidate_mask"], dtype=bool),
        shared_candidate_set_flag=True,
        return_trace=True,
        trace_output_dir=output_dir,
        debug_print_every=0,
    )

    # ---------------- 7) 批量运行 S4-low / mid / high ----------------
    s4_results = {}
    mechanism_rows_raw = []
    core_metric_rows = [analyze_metrics_only("S0", z_s0, neighbors=neighbors_ws)]

    for cfg in exposure_configs:
        group_label = cfg["group"]
        reach_p_max = cfg["reach_p_max"]

        print(f"\n进入 {group_label}：定向动态暴露，reach_p_max = {reach_p_max:.3f} ...")
        result = fj_update_targeted_external_exposure_fixed220(
            s_init=z_pre,
            neighbors=neighbors_ws,
            stubborn_mask=stubborn_mask,
            group_label=group_label,
            reach_p_max=reach_p_max,
            **s4_common_params,
        )
        s4_results[group_label] = result

        core_metric_rows.append(analyze_metrics_only(group_label, result["final_z"], neighbors=neighbors_ws))
        mechanism_rows_raw.append(result["mechanism_summary"])

        print(
            f"{group_label} 完成：step = {result['steps']}, "
            f"last_max_delta = {result['last_max_delta']:.6g}, "
            f"actual_touched_count = {result['mechanism_summary']['actual_touched_count']}, "
            f"mean_reference_shift = {result['mechanism_summary']['mean_reference_shift']:.6f}"
        )

    mechanism_rows = merge_s4_mechanism_with_core(mechanism_rows_raw, core_metric_rows)

    # ---------------- 8) 正确性检查 ----------------
    run_s4_sanity_checks(
        core_metric_rows=core_metric_rows,
        mechanism_rows=mechanism_rows,
        expected_groups=["S4-low", "S4-mid", "S4-high"],
    )

    # ---------------- 9) 导出核心指标表与机制 summary ----------------
    core_metrics_df = save_table(core_metric_rows, core_metrics_path)
    mechanism_summary_df = save_table(mechanism_rows, mechanism_summary_path)

    # ---------------- 10) 控制台打印 ----------------
    print_table_like(
        [
            {
                "group": row["group"],
                "variance": round(row["variance"], 6),
                "disagreement": round(row["disagreement"], 6),
                "extreme_ratio": round(row["extreme_ratio"], 6),
                "strong_ratio": round(row["strong_ratio"], 6),
                "moderate_neutral_ratio": round(row["moderate_neutral_ratio"], 6),
                "ratio_sum_check": round(row["ratio_sum_check"], 6),
            }
            for row in core_metric_rows
        ],
        title="================ 表5-4：S4 各暴露组核心指标表（含 S0） ================",
    )

    print_table_like(
        [
            {
                "group": row["group"],
                "candidate_set_size": row["candidate_set_size"],
                "actual_touched_count": row["actual_touched_count"],
                "group_unique_touched_count": row["group_unique_touched_count"],
                "group_unique_touched_ratio": round(row["group_unique_touched_ratio"], 6),
                "mean_reference_shift": round(row["mean_reference_shift"], 6),
                "touched_only_mean_reference_shift": round(row["touched_only_mean_reference_shift"], 6),
                "final_variance": round(row["final_variance"], 6),
                "final_extreme_ratio": round(row["final_extreme_ratio"], 6),
                "final_strong_ratio": round(row["final_strong_ratio"], 6),
                "final_moderate_neutral_ratio": round(row["final_moderate_neutral_ratio"], 6),
            }
            for row in mechanism_rows
        ],
        title="================ S4 组级机制汇总表 ================",
    )

    print("\n================ S4 动态机制摘要（便于论文核对） ================")
    for row in mechanism_rows:
        print(
            f"{row['group']}: "
            f"actual_touched_count={int(row['actual_touched_count'])}, "
            f"group_unique_touched_ratio={float(row['group_unique_touched_ratio']):.6f}, "
            f"mean_reference_shift={float(row['mean_reference_shift']):.6f}"
        )

    print("\n文件已导出：")
    print(f"  - {core_metrics_path}")
    print(f"  - {mechanism_summary_path}")
    print(f"  - {round_trace_path}")
    print(f"  - {candidate_panel_path}")
    print(f"  - {candidate_set_json_path}")

    # ---------------- 11) 自动绘图并保存 PNG ----------------
    figure_paths = {}
    default_s11_output_dir = os.path.join(
        os.path.expanduser("~"), "Desktop", "pnas图表的统一修改", "S11"
    )
    figure_s11_dir = ensure_output_dir(
        os.environ.get("FIGURE_S11_OUTPUT_DIR", default_s11_output_dir)
    )
    figure_paths["distribution_compare"] = plot_s4_distribution_compare(
        z_s0=z_s0,
        s4_results=s4_results,
        figures_dir=figure_s11_dir,
        bins=20,
    )
    figure_paths["group_composition"] = plot_s4_group_composition(
        core_metrics_rows=core_metric_rows,
        figures_dir=figures_dir,
    )
    figure_paths["mid_migration"] = plot_s4_mid_migration(
        z_pre=z_pre,
        z_s4_mid=s4_results["S4-mid"]["final_z"],
        figures_dir=figures_dir,
    )
    figure_paths["mechanism_check"] = plot_s4_mechanism_check(
        round_trace_path=round_trace_path,
        figures_dir=figures_dir,
    )

    print("\n图片已导出：")
    print(f"  - {figure_paths['distribution_compare']}")
    print(f"  - {figure_paths['group_composition']}")
    print(f"  - {figure_paths['mid_migration']}")
    print(f"  - {figure_paths['mechanism_check']}")

    return {
        "core_metrics_df": core_metrics_df,
        "mechanism_summary_df": mechanism_summary_df,
        "output_dir": output_dir,
        "figures_dir": figures_dir,
        "fixed_candidate_set": fixed_candidate_set,
        "s4_results": s4_results,
        "figure_paths": figure_paths,
    }


if __name__ == "__main__":
    main()
