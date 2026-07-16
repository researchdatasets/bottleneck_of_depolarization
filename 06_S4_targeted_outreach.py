# -*- coding: utf-8 -*-
"""
S4 暴露度分层修订版（完整可运行）
------------------------------------------------
在用户现有 F0 -> S0 -> S4 脚本基础上的补丁式增量修改，核心改动如下：

1. 修复三类比例口径：
   - Extreme: x < 0.2 or x > 0.8
   - ModerateNeutral: 0.4 <= x <= 0.6
   - Strong: 0.2 <= x < 0.4 or 0.6 < x <= 0.8
   并保证 extreme_ratio + strong_ratio + moderate_neutral_ratio = 1

2. 将单一 S4 扩展为三档暴露度：
   - S4-low  : reach_p_max = 0.010
   - S4-mid  : reach_p_max = 0.020
   - S4-high : reach_p_max = 0.040

3. 固定高危候选集：
   - 只基于共同 z_pre、共同 WS 网络、共同 stubborn_mask、共同 FJ 权重计算一次
   - low / mid / high 全部复用同一 candidate_ids，不在组内重新计算

4. 保留原 S4 主体机制：
   - authority / RDN / AR / lambda_mix / p_mix / openness_boost / opinion_boost 等机制保持原思路
   - 三组核心实验差异仅为 reach_p_max

5. 新增导出文件：
   - s4_core_metrics.csv
   - s4_mechanism_summary.csv
   - s4_round_level_trace.csv
   - s4_candidate_panel_long.csv
   - s4_candidate_set.json

6. 新增自动绘图导出：
   - fig_s4_distribution_compare.png
   - fig_s4_group_composition.png
   - fig_s4_mid_migration.png
   - fig_s4_mechanism_check.png

默认输出目录：
   ./s4_exposure_outputs/
图片输出目录：
   ./s4_exposure_outputs/figures/
"""

import csv
import json
import os
from typing import Dict, List, Optional, Sequence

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
# Stage A：增强版群体极化模型（F0） —— 不改原逻辑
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


def compute_metrics_consistent(x):
    """统一使用互斥口径输出核心指标。"""
    x = np.asarray(x, dtype=float)
    ratios = compute_mutually_exclusive_ratios(x)
    return {
        "variance": float(np.var(x)),
        "mean_opinion": float(np.mean(x)),
        "std_opinion": float(np.std(x)),
        **ratios,
    }


# 兼容旧调用名，避免漏改
def compute_metrics(x):
    return compute_metrics_consistent(x)


# ============================================================
# 可选可视化：保留，但统一走新口径
# ============================================================
def plot_pre_post_and_effect(
    s_pre,
    z_post,
    neighbors,
    w_self,
    neighbor_weight,
    title_prefix,
    bins=20,
):
    """
    1×2 图：
    - 左：意见分布叠加直方图（s_pre vs z_post）
    - 右：箭头图（从 s_pre→z_post），颜色=易感性 susceptibility
    """
    s_pre = np.asarray(s_pre, dtype=float)
    z_post = np.asarray(z_post, dtype=float)
    N = len(s_pre)

    deg = np.array([len(neighbors[i]) for i in range(N)], dtype=float)
    centrality = deg / max(N - 1, 1)

    w_self_arr = np.asarray(w_self, dtype=float)
    susceptibility = (deg * neighbor_weight) / (w_self_arr + deg * neighbor_weight + 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sus_cmap = plt.get_cmap("Spectral_r")
    sus_norm = plt.Normalize(vmin=float(np.min(susceptibility)), vmax=float(np.max(susceptibility)))

    ax = axes[0]
    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    ax.hist(s_pre, bins=bin_edges, alpha=0.60, edgecolor="none", label="FJ 前（输入 s）")
    ax.hist(z_post, bins=bin_edges, alpha=0.60, edgecolor="none", label="FJ 后（收敛 z*）")
    ax.set_xlabel("意见值")
    ax.set_ylabel("人数")
    ax.set_title(f"{title_prefix}: 收敛前后分布（叠加）")
    ax.legend(frameon=False)

    ax2 = axes[1]
    sc = ax2.scatter(
        s_pre,
        centrality,
        c=susceptibility,
        s=10,
        cmap=sus_cmap,
        norm=sus_norm,
        alpha=0.9,
        linewidths=0.0,
    )

    step = max(1, N // 350)
    for i in range(0, N, step):
        arrow_color = sus_cmap(sus_norm(susceptibility[i]))
        ax2.annotate(
            "",
            xy=(z_post[i], centrality[i]),
            xytext=(s_pre[i], centrality[i]),
            arrowprops=dict(arrowstyle="->", lw=0.8, alpha=0.75, color=arrow_color),
        )

    ax2.set_xlabel("意见值")
    ax2.set_ylabel("中心性（度中心性）")
    ax2.set_title(f"{title_prefix}: 收敛前后变化（箭头：s→z*）")

    for xline, ls in [(0.2, ":"), (0.8, ":"), (0.5, "--")]:
        ax2.axvline(xline, linestyle=ls, linewidth=1.0, alpha=0.8)

    cbar = plt.colorbar(sc, ax=ax2)
    cbar.set_label("易感性（susceptibility）")

    plt.tight_layout()
    plt.show()


def analyze_and_plot(z_pre, z_post, neighbors, w_self, neighbor_weight, title_prefix):
    metrics_pre = compute_metrics_consistent(z_pre)
    metrics_post = compute_metrics_consistent(z_post)

    print(f"\n================ {title_prefix} 结果 ================")
    print(f"方差（极化指数）     : 之前 = {metrics_pre['variance']:.4f}  →  之后 = {metrics_post['variance']:.4f}")
    print(f"极端派比例          : 之前 = {metrics_pre['extreme_ratio']:.3f}  →  之后 = {metrics_post['extreme_ratio']:.3f}")
    print(f"强倾向派比例        : 之前 = {metrics_pre['strong_ratio']:.3f}  →  之后 = {metrics_post['strong_ratio']:.3f}")
    print(f"温和/中立比例       : 之前 = {metrics_pre['moderate_neutral_ratio']:.3f}  →  之后 = {metrics_post['moderate_neutral_ratio']:.3f}")
    print(f"三类比例和检查      : 之前 = {metrics_pre['ratio_sum_check']:.6f}  →  之后 = {metrics_post['ratio_sum_check']:.6f}")

    plot_pre_post_and_effect(
        s_pre=z_pre,
        z_post=z_post,
        neighbors=neighbors,
        w_self=w_self,
        neighbor_weight=neighbor_weight,
        bins=20,
        title_prefix=title_prefix,
    )
    return metrics_post


def analyze_metrics_only(group_label, z_post):
    metrics = compute_metrics_consistent(z_post)
    return {
        "group": group_label,
        "variance": metrics["variance"],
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
                "step": int(row["step"]),
                "actual_touched_ratio": float(row["actual_touched_ratio"]),
                "mean_reference_shift": float(row["mean_reference_shift"]),
            })
    return rows


# ============================================================
# 新增：S4 自动绘图函数（最小增量补丁）
# 这次继续补丁：将原黑白图改为彩色图，不改任何实验机制与数据导出逻辑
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


def plot_s4_distribution_compare(z_s0, s4_results, figures_dir, bins=20):
    """图1：S0 / S4-low / S4-mid / S4-high 终态意见分布对比（彩色版）。"""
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


def plot_s4_group_composition(core_metrics_rows, figures_dir):
    """图2：S0 / S4-low / S4-mid / S4-high 三类区间占比堆叠柱图（彩色版）。"""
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
    """图3：共同初态 z_pre 与 S4-mid 终态之间的迁移散点图（彩色版）。"""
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
    """图4：基于逐轮 trace 的机制检验图（彩色版）。"""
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
            sub = df[df["group"] == group].sort_values("step")
            if sub.empty:
                continue
            axes[0].plot(
                sub["step"].to_numpy(),
                sub["actual_touched_ratio"].astype(float).to_numpy(),
                linestyle=style_map[group],
                color=color_map[group],
                linewidth=2.0,
                label=group,
            )
            axes[1].plot(
                sub["step"].to_numpy(),
                sub["mean_reference_shift"].astype(float).to_numpy(),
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
            sub = sorted(grouped[group], key=lambda r: r["step"])
            if not sub:
                continue
            steps = [r["step"] for r in sub]
            touched_ratio = [r["actual_touched_ratio"] for r in sub]
            ref_shift = [r["mean_reference_shift"] for r in sub]
            axes[0].plot(steps, touched_ratio, linestyle=style_map[group], color=color_map[group], linewidth=2.0, label=group)
            axes[1].plot(steps, ref_shift, linestyle=style_map[group], color=color_map[group], linewidth=2.0, label=group)

    axes[0].set_ylabel("actual_touched_ratio")
    axes[0].set_title("Mechanism check: actual touched ratio by step")
    axes[0].grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.35)
    axes[0].legend(frameon=False)

    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("mean_reference_shift")
    axes[1].set_title("Mechanism check: mean reference shift by step")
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

    注意：
    - 排除 stubborn_mask
    - 只算一次，后续 S4-low / mid / high 全部复用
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
        # 为尽量贴近原脚本，保留“按总 N 乘 nudge_fraction”的规模口径，
        # 再从非 stubborn 人群中取 top_score。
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
# S4：权威机构说明暴露度 + 动态 nudge（固定 220 步）
# 保留原主体机制，在此基础上扩展：
# - 外部固定候选集
# - 暴露度分层
# - 逐轮 / 候选面板追踪
# ============================================================
def fj_update_authority_rdn_ar_nudge_fixed220(
    s_init,
    neighbors,
    stubborn_mask,
    self_weight_normal=150.0,
    self_weight_stubborn=300.0,
    neighbor_weight=0.5,

    # 权威信号构造
    authority_value=0.5,
    lambda_mix=0.22,
    sample_k=35,

    # RDN 强度 D
    D_max=0.12,
    D_warmup_steps=60,

    # AR 响应度上限 R
    R_max=0.85,

    # 暴露触达率
    reach_p_max=0.020,
    reach_warmup_steps=60,

    # 网络层随机混合
    p_mix_max=0.006,
    p_mix_warmup_steps=80,

    # 触达对象选择参数（正式分组比较时固定候选集优先）
    nudge_fraction=0.60,
    nudge_selection="top_score",

    per_agent_unique_sample=True,
    opposite_frac=0.50,

    max_move_fraction=0.20,
    openness_boost=0.25,
    w_self_floor_ratio=0.50,
    opinion_boost=0.75,

    max_steps=220,

    # 可比性控制
    master_seed=20250101,
    seed=None,  # 兼容旧参数
    group_label="S4",
    fixed_candidate_mask=None,
    fixed_candidate_ids=None,
    shared_candidate_set_flag=False,

    # 轨迹记录
    return_trace=True,
    trace_output_dir=None,
    debug_print_every=0,
):
    """
    在原 S4 主体机制上做增量扩展：
    1. 若传入 fixed_candidate_mask / fixed_candidate_ids，则必须优先复用固定高危候选集；
    2. low / mid / high 核心只改 reach_p_max；
    3. 可输出逐轮 trace 与候选面板长表。
    """
    actual_seed = master_seed if seed is None else seed
    rng = np.random.RandomState(actual_seed)

    s0 = np.asarray(s_init, dtype=float)
    N = len(s0)

    s_dyn = s0.copy()
    z = s0.copy()

    w_self = np.where(stubborn_mask, self_weight_stubborn, self_weight_normal).astype(float)
    deg = np.array([len(neighbors[i]) for i in range(N)], dtype=float)
    susceptibility = (deg * neighbor_weight) / (w_self + deg * neighbor_weight + 1e-12)
    all_idx = np.arange(N)

    # ---------------- 固定候选集优先 ----------------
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
            extremity0 = np.abs(z - 0.5) / 0.5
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

    candidate_pos = -np.ones(N, dtype=int)
    candidate_pos[candidate_ids] = np.arange(candidate_set_size, dtype=int)

    initial_candidate_s_dyn = s_dyn[candidate_ids].copy()
    initial_candidate_z = z[candidate_ids].copy()

    candidate_touch_counts = np.zeros(candidate_set_size, dtype=int)
    ever_touched_mask = np.zeros(candidate_set_size, dtype=bool)

    round_trace_records = [] if (return_trace and trace_output_dir is None) else None
    candidate_panel_records = [] if (return_trace and trace_output_dir is None) else None

    round_trace_path = None
    candidate_panel_path = None

    round_trace_fieldnames = [
        "group", "step",
        "actual_touched_count", "actual_touched_ratio",
        "cumulative_touch_count", "cumulative_unique_touched_count",
        "mean_reference_shift", "mean_opinion_shift",
        "D_t", "reach_p_t", "p_mix_t",
        "touched_ids_json",
    ]
    candidate_panel_fieldnames = [
        "group", "step", "candidate_id",
        "touched_this_step", "cumulative_touched_count",
        "s_dyn_t", "z_t",
        "reference_shift_from_initial", "opinion_shift_from_initial",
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

    for step in range(1, max_steps + 1):
        z_new = z.copy()
        max_delta = 0.0

        D_t = schedule_linear(step, D_warmup_steps, D_max)
        reach_p_t = schedule_linear(step, reach_warmup_steps, reach_p_max)
        p_mix_t = schedule_linear(step, p_mix_warmup_steps, p_mix_max)

        touched_this_step = np.zeros(candidate_set_size, dtype=bool)
        touched_ids = []

        left_idx = np.where(z < 0.5)[0]
        right_idx = np.where(z >= 0.5)[0]

        for i in range(N):
            neigh = neighbors[i]
            di = len(neigh)

            exposed = False
            g_i_last = None
            move_frac_last = 0.0

            if candidate_mask[i]:
                zi = float(z[i])
                extremity = abs(zi - 0.5) / 0.5
                extremity = float(np.clip(extremity, 0.0, 1.0))

                R_i = float(R_max) * (0.35 + 0.65 * extremity) * (0.70 + 0.30 * float(susceptibility[i]))
                R_i = float(np.clip(R_i, 0.0, float(R_max)))

                p_i = reach_p_t * (0.55 + 0.45 * extremity)
                p_i = float(np.clip(p_i, 0.0, 1.0))

                if rng.rand() < p_i:
                    exposed = True
                    local_pos = candidate_pos[i]
                    if local_pos >= 0:
                        touched_this_step[local_pos] = True
                        candidate_touch_counts[local_pos] += 1
                        ever_touched_mask[local_pos] = True
                    touched_ids.append(int(i))

                    k_s = min(int(sample_k), N)
                    if per_agent_unique_sample and k_s > 0:
                        n_op = int(round(k_s * float(np.clip(opposite_frac, 0.0, 1.0))))
                        n_rd = k_s - n_op

                        if zi < 0.5:
                            opp_pool = right_idx
                        else:
                            opp_pool = left_idx

                        parts = []
                        if n_op > 0 and opp_pool.size > 0:
                            parts.append(rng.choice(opp_pool, size=n_op, replace=True))
                        if n_rd > 0:
                            parts.append(rng.choice(all_idx, size=n_rd, replace=True))

                        sample_idx = np.concatenate(parts) if parts else rng.choice(all_idx, size=k_s, replace=True)
                        sample_mean = float(np.mean(z[sample_idx]))
                    else:
                        sample_idx = rng.choice(all_idx, size=k_s, replace=True)
                        sample_mean = float(np.mean(z[sample_idx]))

                    g_i = (1.0 - float(lambda_mix)) * float(authority_value) + float(lambda_mix) * sample_mean
                    g_i_last = g_i

                    move_frac = D_t * R_i
                    move_frac = float(np.clip(move_frac, 0.0, float(max_move_fraction)))
                    move_frac_last = move_frac
                    s_dyn[i] = np.clip(s_dyn[i] + move_frac * (g_i - s_dyn[i]), 0.0, 1.0)

            w_self_eff = w_self[i]
            if exposed and (not stubborn_mask[i]):
                w_self_eff = max(
                    w_self[i] * (1.0 - float(openness_boost)),
                    w_self[i] * float(w_self_floor_ratio)
                )

            denom = w_self_eff
            neigh_sum = 0.0
            if di > 0:
                fixed_sum = float(np.sum(z[list(neigh)]))
                if p_mix_t > 0:
                    rnd_idx = rng.choice(all_idx, size=di, replace=True)
                    random_sum = float(np.sum(z[rnd_idx]))
                    mixed_sum = (1.0 - p_mix_t) * fixed_sum + p_mix_t * random_sum
                else:
                    mixed_sum = fixed_sum

                neigh_sum = neighbor_weight * mixed_sum
                denom += neighbor_weight * di

            if denom <= 1e-12:
                z_new[i] = s_dyn[i]
            else:
                z_new[i] = (w_self_eff * s_dyn[i] + neigh_sum) / denom

            if exposed and (g_i_last is not None):
                z_new[i] = np.clip(
                    z_new[i] + float(opinion_boost) * float(move_frac_last) * (float(g_i_last) - float(z_new[i])),
                    0.0,
                    1.0,
                )

            delta = abs(z_new[i] - z[i])
            if delta > max_delta:
                max_delta = delta

        z = np.clip(z_new, 0.0, 1.0)
        last_max_delta = max_delta

        if candidate_set_size > 0:
            reference_shift_signed = s_dyn[candidate_ids] - initial_candidate_s_dyn
            opinion_shift_signed = z[candidate_ids] - initial_candidate_z
            mean_reference_shift = float(np.mean(np.abs(reference_shift_signed)))
            mean_opinion_shift = float(np.mean(np.abs(opinion_shift_signed)))
        else:
            reference_shift_signed = np.array([], dtype=float)
            opinion_shift_signed = np.array([], dtype=float)
            mean_reference_shift = 0.0
            mean_opinion_shift = 0.0

        actual_touched_count = int(touched_this_step.sum())
        actual_touched_ratio = float(actual_touched_count / candidate_set_size) if candidate_set_size > 0 else 0.0
        cumulative_touch_count = int(candidate_touch_counts.sum())
        cumulative_unique_touched_count = int(ever_touched_mask.sum())

        round_row = {
            "group": group_label,
            "step": int(step),
            "actual_touched_count": actual_touched_count,
            "actual_touched_ratio": actual_touched_ratio,
            "cumulative_touch_count": cumulative_touch_count,
            "cumulative_unique_touched_count": cumulative_unique_touched_count,
            "mean_reference_shift": mean_reference_shift,
            "mean_opinion_shift": mean_opinion_shift,
            "D_t": float(D_t),
            "reach_p_t": float(reach_p_t),
            "p_mix_t": float(p_mix_t),
            "touched_ids_json": json_dumps_compact([int(v) for v in touched_ids]),
        }

        if round_trace_records is not None:
            round_trace_records.append(round_row)
        elif round_trace_path is not None:
            append_csv_row(round_trace_path, round_trace_fieldnames, round_row)

        if candidate_set_size > 0:
            for local_pos, cid in enumerate(candidate_ids):
                panel_row = {
                    "group": group_label,
                    "step": int(step),
                    "candidate_id": int(cid),
                    "touched_this_step": int(touched_this_step[local_pos]),
                    "cumulative_touched_count": int(candidate_touch_counts[local_pos]),
                    "s_dyn_t": float(s_dyn[cid]),
                    "z_t": float(z[cid]),
                    "reference_shift_from_initial": float(reference_shift_signed[local_pos]),
                    "opinion_shift_from_initial": float(opinion_shift_signed[local_pos]),
                }
                if candidate_panel_records is not None:
                    candidate_panel_records.append(panel_row)
                elif candidate_panel_path is not None:
                    append_csv_row(candidate_panel_path, candidate_panel_fieldnames, panel_row)

        if debug_print_every and (step % int(debug_print_every) == 0):
            print(
                f"[{group_label}] step={step:3d} | "
                f"D={D_t:.4f} | reach_p={reach_p_t:.4f} | p_mix={p_mix_t:.4f} | "
                f"touched={actual_touched_count:4d} | cum_touch={cumulative_touch_count:5d} | "
                f"max_delta={max_delta:.3e}"
            )

    if candidate_set_size > 0:
        final_reference_shift_abs = np.abs(s_dyn[candidate_ids] - initial_candidate_s_dyn)
        final_opinion_shift_abs = np.abs(z[candidate_ids] - initial_candidate_z)
        candidate_metrics = compute_metrics_consistent(z[candidate_ids])
        group_mean_reference_shift = float(np.mean(final_reference_shift_abs))
        group_mean_opinion_shift = float(np.mean(final_opinion_shift_abs))
        group_unique_touched_ratio = float(np.mean(ever_touched_mask))
    else:
        candidate_metrics = {
            "variance": 0.0,
            "extreme_ratio": 0.0,
            "strong_ratio": 0.0,
            "moderate_neutral_ratio": 0.0,
            "ratio_sum_check": 0.0,
        }
        group_mean_reference_shift = 0.0
        group_mean_opinion_shift = 0.0
        group_unique_touched_ratio = 0.0

    total_touch_opportunities = max(candidate_set_size * max_steps, 1)
    cumulative_touch_count = int(candidate_touch_counts.sum())
    summary_actual_touched_ratio = float(cumulative_touch_count / total_touch_opportunities)

    high_risk_group_metrics = {
        "group_internal_variance": float(candidate_metrics["variance"]),
        "group_extreme_ratio": float(candidate_metrics["extreme_ratio"]),
        "group_strong_ratio": float(candidate_metrics["strong_ratio"]),
        "group_moderate_neutral_ratio": float(candidate_metrics["moderate_neutral_ratio"]),
        "group_mean_reference_shift": group_mean_reference_shift,
        "group_mean_opinion_shift": group_mean_opinion_shift,
        "group_unique_touched_ratio": group_unique_touched_ratio,
    }

    mechanism_summary = {
        "group": group_label,
        "candidate_set_size": candidate_set_size,
        "candidate_ids": json_dumps_compact([int(v) for v in candidate_ids.tolist()]),
        "actual_touched_count": cumulative_touch_count,
        "actual_touched_ratio": summary_actual_touched_ratio,
        "cumulative_touch_count": cumulative_touch_count,
        "mean_reference_shift": group_mean_reference_shift,
        "high_risk_group_metrics": json_dumps_compact(high_risk_group_metrics),
        "shared_candidate_set_flag": bool(shared_candidate_set_flag),
        # 额外保留，便于后续补图
        "cumulative_unique_touched_count": int(ever_touched_mask.sum()),
        "group_mean_opinion_shift": group_mean_opinion_shift,
        "group_unique_touched_ratio": group_unique_touched_ratio,
        "last_max_delta": float(last_max_delta),
    }

    result = {
        "final_z": z,
        "final_s_dyn": s_dyn,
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

    # 文件路径
    core_metrics_path = os.path.join(output_dir, "s4_core_metrics.csv")
    mechanism_summary_path = os.path.join(output_dir, "s4_mechanism_summary.csv")
    round_trace_path = os.path.join(output_dir, "s4_round_level_trace.csv")
    candidate_panel_path = os.path.join(output_dir, "s4_candidate_panel_long.csv")
    candidate_set_json_path = os.path.join(output_dir, "s4_candidate_set.json")

    # 先重置逐轮 / 候选长表，避免多次运行叠加
    reset_csv_file(round_trace_path, [
        "group", "step",
        "actual_touched_count", "actual_touched_ratio",
        "cumulative_touch_count", "cumulative_unique_touched_count",
        "mean_reference_shift", "mean_opinion_shift",
        "D_t", "reach_p_t", "p_mix_t",
        "touched_ids_json",
    ])
    reset_csv_file(candidate_panel_path, [
        "group", "step", "candidate_id",
        "touched_this_step", "cumulative_touched_count",
        "s_dyn_t", "z_t",
        "reference_shift_from_initial", "opinion_shift_from_initial",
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
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n固定高危候选集已构建：")
    print(f"  - candidate_set_size = {fixed_candidate_set['candidate_set_size']}")
    print(f"  - shared_candidate_set_flag = {fixed_candidate_set['shared_candidate_set_flag']}")
    print("  - low / mid / high 将复用同一 candidate_ids")

    # ---------------- 6) S4 暴露度分组：只改 reach_p_max ----------------
    exposure_configs = [
        {"group": "S4-low", "reach_p_max": 0.010},
        {"group": "S4-mid", "reach_p_max": 0.020},
        {"group": "S4-high", "reach_p_max": 0.040},
    ]

    # 其余参数完全沿用当前单组 S4 口径
    s4_common_params = dict(
        self_weight_normal=self_weight_normal,
        self_weight_stubborn=self_weight_stubborn,
        neighbor_weight=neighbor_weight,
        authority_value=0.5,
        lambda_mix=0.22,
        sample_k=35,
        D_max=0.12,
        D_warmup_steps=60,
        R_max=0.85,
        reach_warmup_steps=60,
        p_mix_max=0.006,
        p_mix_warmup_steps=80,
        nudge_fraction=0.60,
        nudge_selection="top_score",
        per_agent_unique_sample=True,
        opposite_frac=0.50,
        openness_boost=0.25,
        w_self_floor_ratio=0.50,
        opinion_boost=0.75,
        max_move_fraction=0.20,
        max_steps=220,
        master_seed=20250101,  # 三组共用同一随机起点
        fixed_candidate_mask=np.asarray(fixed_candidate_set["candidate_mask"], dtype=bool),
        shared_candidate_set_flag=True,
        return_trace=True,
        trace_output_dir=output_dir,
        debug_print_every=0,
    )

    # ---------------- 7) 批量运行 S4-low / mid / high ----------------
    s4_results = {}
    mechanism_rows = []
    core_metric_rows = [analyze_metrics_only("S0", z_s0)]

    for cfg in exposure_configs:
        group_label = cfg["group"]
        reach_p_max = cfg["reach_p_max"]

        print(f"\n进入 {group_label}：仅调 reach_p_max = {reach_p_max:.3f} ...")
        result = fj_update_authority_rdn_ar_nudge_fixed220(
            s_init=z_pre,
            neighbors=neighbors_ws,
            stubborn_mask=stubborn_mask,
            group_label=group_label,
            reach_p_max=reach_p_max,
            **s4_common_params,
        )
        s4_results[group_label] = result

        core_metric_rows.append(analyze_metrics_only(group_label, result["final_z"]))
        mechanism_rows.append(result["mechanism_summary"])

        print(
            f"{group_label} 完成：step = {result['steps']}, "
            f"last_max_delta = {result['last_max_delta']:.6g}, "
            f"cumulative_touch_count = {result['mechanism_summary']['cumulative_touch_count']}"
        )

    # ---------------- 8) 导出核心指标表与机制 summary ----------------
    core_metrics_df = save_table(core_metric_rows, core_metrics_path)
    mechanism_summary_df = save_table(mechanism_rows, mechanism_summary_path)

    # ---------------- 9) 控制台打印简洁汇总 ----------------
    print_table_like(
        [
            {
                "group": row["group"],
                "variance": round(row["variance"], 6),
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
                "actual_touched_ratio": round(row["actual_touched_ratio"], 6),
                "cumulative_touch_count": row["cumulative_touch_count"],
                "mean_reference_shift": round(row["mean_reference_shift"], 6),
                "shared_candidate_set_flag": row["shared_candidate_set_flag"],
            }
            for row in mechanism_rows
        ],
        title="================ S4 机制表摘要 ================",
    )

    print("\n文件已导出：")
    print(f"  - {core_metrics_path}")
    print(f"  - {mechanism_summary_path}")
    print(f"  - {round_trace_path}")
    print(f"  - {candidate_panel_path}")
    print(f"  - {candidate_set_json_path}")

    # ---------------- 10) 新增：自动绘图并保存 PNG ----------------
    figure_paths = {}
    figure_paths["distribution_compare"] = plot_s4_distribution_compare(
        z_s0=z_s0,
        s4_results=s4_results,
        figures_dir=figures_dir,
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

    # 可选：只在需要时手动开启旧图窗，避免批量导出被图窗阻塞
    enable_plots = False
    if enable_plots:
        analyze_and_plot(z_pre, z_s0, neighbors_ws, w_self_s0, neighbor_weight, "FJ 控制组 S0")
        analyze_and_plot(z_pre, s4_results["S4-mid"]["final_z"], neighbors_ws, s4_results["S4-mid"]["w_self"], neighbor_weight, "S4-mid")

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
