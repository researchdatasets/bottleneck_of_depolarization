# -*- coding: utf-8 -*-
"""
在现有项目代码基础上的“补丁式增量修改”版本：
================================================
本文件保留并复用了你现有脚本中的核心机制与参数口径，仅新增：
1) 30 次重复仿真总控框架；
2) 以“完整仿真 run”为统计单位的配对 Wilcoxon 检验；
3) Holm 多重比较校正；
4) run_level_results.csv 与 stats_tests_s1_s3_vs_s0.csv 导出；
5) 控制台摘要输出。

复用来源（按你上传代码中的现有逻辑整理）：
- Stage A / F0：复用 enhanced_polarization_model 的核心极化生成逻辑，仅把固定 seed 改为可传入 seed；
- S0：复用 watts_strogatz_neighbors + fj_update_to_convergence 的 FJ 基线逻辑；
- S1：复用 local_camp_mask + select_targets + fj_update_to_convergence_expressed_neutral；
- S2：复用全局中立暴露的混合更新逻辑；
- S3：复用 build_heterogeneous_network_from_base 的结构重连逻辑；
- 指标口径：variance 与 extreme_ratio 保持现有论文口径；strong_ratio / moderate_neutral_ratio 使用互斥三区间口径导出。

说明：
- 本脚本不会改动你原有 F0、S0、S1、S2、S3 的机制定义；
- 同一 run 内，S0 / S1 / S2 / S3 共享同一个 F0 与同一个基线网络；
- 不同 run 之间，通过不同 seed 重新生成 F0 与网络；
- 统计单位严格是“完整 run”，不是节点。
"""

from __future__ import annotations

import os
import csv
import math
import traceback
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np

try:
    import pandas as pd
except Exception:
    pd = None

try:
    from scipy.stats import wilcoxon
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "本脚本需要 scipy 才能执行配对 Wilcoxon 检验。"
    ) from exc


# ============================================================
# 一、全局参数（严格沿用现有项目口径）
# ============================================================
MASTER_SEED = 20260402
N_RUNS = 30

# -------- Stage A / F0（沿用现有增强极化模型）--------
N = 1000
NUM_STUBBORN_NEUTRAL = 40
STAGE_A_MAX_STEPS = 1_000_000
STAGE_A_RECORD_EVERY = 20_000
STAGE_A_PROGRESS_EVERY = 100_000

# -------- WS 网络 / FJ --------
WS_K = 10
WS_P = 0.10
SELF_WEIGHT_NORMAL = 150.0
SELF_WEIGHT_STUBBORN = 300.0
NEIGHBOR_WEIGHT = 0.5
FJ_MAX_STEPS = 100
FJ_TOL = 1e-6

# -------- S1：局部中立暴露 --------
S1_BUDGETS = {
    "S1-low": 20,
    "S1-mid": 40,
    "S1-high": 60,
}
S1_NEUTRAL_VALUE = 0.5
S1_SELECTION_METHOD = "degree"  # 与现有脚本一致
S1_LOCAL_BAND = (0.4, 0.6)
S1_LOCAL_SIDE = "auto"

# -------- S2：全局中立暴露 --------
S2_LAMBDAS = {
    "S2-low": 0.05,
    "S2-mid": 0.10,
    "S2-high": 0.15,
}
S2_NEUTRAL_VALUE = 0.5

# -------- S3：结构性异质暴露 --------
S3_REWIRE_FRACTIONS = {
    "S3-low": 0.05,
    "S3-mid": 0.10,
    "S3-high": 0.15,
}

# -------- 指标阈值（与你当前论文正文口径一致）--------
EXTREME_LOW = 0.2
EXTREME_HIGH = 0.8
MODERATE_LOW = 0.4
MODERATE_HIGH = 0.6

GROUP_ORDER = [
    "S0",
    "S1-low", "S1-mid", "S1-high",
    "S2-low", "S2-mid", "S2-high",
    "S3-low", "S3-mid", "S3-high",
]
STAT_COMPARISONS = [g for g in GROUP_ORDER if g != "S0"]
STAT_METRICS = ["variance", "extreme_ratio"]

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "repeated_stats_outputs")
RUN_LEVEL_CSV = os.path.join(OUTPUT_DIR, "run_level_results.csv")
STATS_CSV = os.path.join(OUTPUT_DIR, "stats_tests_s1_s3_vs_s0.csv")


# ============================================================
# 二、基础工具
# ============================================================
def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def safe_mean(x: List[float]) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size > 0 else float("nan")



def safe_median(x: List[float]) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size > 0 else float("nan")



def degree_array(neighbors) -> np.ndarray:
    return np.array([len(neighbors[i]) for i in range(len(neighbors))], dtype=float)


# ============================================================
# 三、Stage A：共同初态 F0（参数化 seed 的增强极化模型）
#    —— 复用你现有 enhanced_polarization_model 的核心逻辑
# ============================================================
def enhanced_polarization_model_seeded(
    seed: int,
    *,
    max_steps: int = STAGE_A_MAX_STEPS,
    verbose: bool = False,
):
    """
    这是对你现有 enhanced_polarization_model() 的“最小必要改造版”：
    仅把固定 np.random.seed(42) 改成可传入 seed，方便做 30 次重复仿真；
    其余机制、阈值与更新逻辑保持一致。

    返回：
    - s_i: 初始意见
    - z: Stage A 结束后的共同初态 F0（供 S0/S1/S2/S3 共用）
    - stubborn_mask: 中立顽固者掩码
    - 其他过程量（保留，便于后续需要时扩展）
    """
    np.random.seed(seed)

    if verbose:
        print("=" * 60)
        print("   增强极化模型 - 少量中立顽固者 + 统一容忍度（调参版）")
        print("=" * 60)

    # ---------- 1. 初始意见 & 中立顽固者 ----------
    s_i = np.random.normal(0.5, 0.2, N)
    s_i = np.clip(s_i, 0, 1)

    stubborn_indices = np.random.choice(N, NUM_STUBBORN_NEUTRAL, replace=False)
    stubborn_mask = np.zeros(N, dtype=bool)
    stubborn_mask[stubborn_indices] = True
    s_i[stubborn_mask] = np.random.uniform(0.45, 0.55, size=NUM_STUBBORN_NEUTRAL)

    z = s_i.copy()

    # ---------- 2. 核心参数（保持不变） ----------
    E = 0.12
    T_global = 0.17
    R_attraction = 0.13
    R_repulsion = 0.40
    P_self_interest = 0.08
    R_attraction_stubborn = 0.02
    R_repulsion_stubborn = 0.02

    polarization_history = []
    extreme_history = []
    moderate_history = []
    neutral_history = []
    interaction_count = {"attraction": 0, "repulsion": 0}

    moderate_promotion = 0.9
    convergence_count = 0

    for step in range(max_steps):
        i, j = np.random.choice(N, 2, replace=False)
        d = abs(z[i] - z[j])
        is_stubborn = stubborn_mask[i]

        # ---------- 定期统计整体情况 ----------
        if step % STAGE_A_RECORD_EVERY == 0:
            current_extreme = (np.sum(z < 0.2) + np.sum(z > 0.8)) / N
            current_moderate = (
                np.sum((z >= 0.2) & (z < 0.4)) +
                np.sum((z > 0.6) & (z <= 0.8))
            ) / N
            current_neutral = np.sum((z >= 0.4) & (z <= 0.6)) / N

            target_extreme = 0.35
            target_moderate = 0.40
            target_neutral = 0.05

            deviation = (
                abs(current_extreme - target_extreme) +
                abs(current_moderate - target_moderate) +
                abs(current_neutral - target_neutral)
            ) / 3

            if current_moderate < 0.30:
                moderate_promotion = min(1.3, moderate_promotion + 0.08)
            elif current_moderate > 0.50:
                moderate_promotion = max(0.6, moderate_promotion - 0.10)

            if deviation < 0.08:
                convergence_count += 1
            else:
                convergence_count = 0

            if convergence_count >= 3 and step > 300000:
                if verbose:
                    print(f"提前收敛于第 {step} 步")
                break

            current_var = np.var(z)
            extreme_left = np.sum(z < 0.2) / N
            strong_left = np.sum((z >= 0.2) & (z < 0.4)) / N
            center = np.sum((z >= 0.4) & (z <= 0.6)) / N
            strong_right = np.sum((z > 0.6) & (z <= 0.8)) / N
            extreme_right = np.sum(z > 0.8) / N

            polarization_history.append(current_var)
            extreme_history.append(extreme_left + extreme_right)
            moderate_history.append(strong_left + strong_right)
            neutral_history.append(center)

            if verbose and step % STAGE_A_PROGRESS_EVERY == 0:
                print(
                    f"进度: {step / 10000:.0f} 万步 | "
                    f"极端: {extreme_history[-1] * 100:.1f}% | "
                    f"温和: {moderate_history[-1] * 100:.1f}% | "
                    f"中立: {neutral_history[-1] * 100:.1f}%"
                )
                print(f"  当前 moderate_promotion = {moderate_promotion:.2f}")

        # ---------- 4. 经济自利益机制 ----------
        if np.random.random() < P_self_interest:
            if is_stubborn:
                target = 0.5 + np.random.normal(0, 0.02)
            else:
                if z[i] < 0.3:
                    if z[i] < 0.15:
                        target = 0.25 + np.random.normal(0, 0.08)
                    else:
                        target = 0.3 + np.random.normal(0, 0.05)
                elif z[i] > 0.7:
                    if z[i] > 0.85:
                        target = 0.75 + np.random.normal(0, 0.08)
                    else:
                        target = 0.7 + np.random.normal(0, 0.05)
                else:
                    r = np.random.random()
                    if r < 0.4:
                        if z[i] < 0.5:
                            target = 0.35 + np.random.normal(0, 0.06)
                        else:
                            target = 0.65 + np.random.normal(0, 0.06)
                    elif r < 0.8:
                        target = z[i]
                    else:
                        if z[i] < 0.5:
                            target = 0.20 + np.random.normal(0, 0.05)
                        else:
                            target = 0.80 + np.random.normal(0, 0.05)

            if is_stubborn:
                delta = R_attraction_stubborn * (target - z[i]) * 0.8
            else:
                delta = R_attraction * (target - z[i]) * 0.8

            z[i] = np.clip(z[i] + delta, 0, 1)
            continue

        # ---------- 5. 社会交互：吸引 & 排斥 ----------
        interaction_prob = (0.5) ** (d / E)

        if np.random.random() < interaction_prob:
            if is_stubborn:
                R_attr = R_attraction_stubborn
                R_rep = R_repulsion_stubborn
            else:
                R_attr = R_attraction
                R_rep = R_repulsion

            if d <= T_global:
                interaction_count["attraction"] += 1
                delta = R_attr * (z[j] - z[i]) * (moderate_promotion if not is_stubborn else 1.0)
                z[i] = np.clip(z[i] + delta, 0, 1)
            else:
                interaction_count["repulsion"] += 1
                base_repulsion = R_rep * d

                if 0.2 <= z[i] <= 0.4 or 0.6 <= z[i] <= 0.8:
                    repulsion_strength = base_repulsion * 1.0
                elif 0.4 < z[i] < 0.6 and (not is_stubborn):
                    repulsion_strength = base_repulsion * 1.3
                else:
                    repulsion_strength = base_repulsion

                if z[j] > z[i]:
                    delta = -repulsion_strength
                else:
                    delta = repulsion_strength

                z[i] = np.clip(z[i] + delta, 0, 1)

                if (
                    (not is_stubborn) and
                    (((0.25 <= z[i] <= 0.35) or (0.65 <= z[i] <= 0.75))) and
                    np.random.random() < 0.25
                ):
                    if 0.25 <= z[i] <= 0.35:
                        z[i] = 0.30
                    else:
                        z[i] = 0.70

        # ---------- 6. 智能边界控制 ----------
        boundary_prob = 0.20

        if not is_stubborn:
            if z[i] < 0.15 and np.random.random() < boundary_prob:
                push_distance = min(0.08, 0.23 - z[i])
                z[i] = np.clip(z[i] + push_distance, 0, 1)
            elif z[i] > 0.85 and np.random.random() < boundary_prob:
                push_distance = min(0.08, z[i] - 0.77)
                z[i] = np.clip(z[i] - push_distance, 0, 1)
            elif 0.4 <= z[i] <= 0.6 and np.random.random() < 0.15:
                if np.random.random() < 0.5:
                    z[i] = np.clip(z[i] - 0.15, 0.2, 0.4)
                else:
                    z[i] = np.clip(z[i] + 0.15, 0.6, 0.8)
        else:
            if 0.4 <= z[i] <= 0.6 and np.random.random() < 0.1:
                z[i] = 0.5 + np.random.normal(0, 0.02)
            if z[i] < 0.4:
                z[i] = min(0.4, z[i] + 0.02)
            elif z[i] > 0.6:
                z[i] = max(0.6, z[i] - 0.02)

    return (
        s_i,
        z,
        polarization_history,
        extreme_history,
        moderate_history,
        neutral_history,
        interaction_count,
        stubborn_mask,
    )


# ============================================================
# 四、共同网络与 FJ 更新
# ============================================================
def watts_strogatz_neighbors(N_nodes: int, k: int, p_rewire: float, seed: int = 123):
    """
    复用你现有 S0_FJ.py 中的 WS 邻接表实现。
    """
    rng = np.random.default_rng(seed)
    neighbors = [set() for _ in range(N_nodes)]
    half = k // 2

    for i in range(N_nodes):
        for d in range(1, half + 1):
            j = (i + d) % N_nodes
            neighbors[i].add(j)
            neighbors[j].add(i)

    for i in range(N_nodes):
        for d in range(1, half + 1):
            j = (i + d) % N_nodes
            if rng.random() < p_rewire:
                if j in neighbors[i]:
                    neighbors[i].remove(j)
                if i in neighbors[j]:
                    neighbors[j].remove(i)

                forbidden = neighbors[i] | {i}
                candidates = np.array([x for x in range(N_nodes) if x not in forbidden], dtype=int)
                new_j = int(rng.choice(candidates))
                neighbors[i].add(new_j)
                neighbors[new_j].add(i)
    return neighbors



def fj_update_to_convergence(
    s_init: np.ndarray,
    neighbors,
    stubborn_mask: np.ndarray,
    self_weight_normal: float = SELF_WEIGHT_NORMAL,
    self_weight_stubborn: float = SELF_WEIGHT_STUBBORN,
    neighbor_weight: float = NEIGHBOR_WEIGHT,
    max_steps: int = FJ_MAX_STEPS,
    tol: float = FJ_TOL,
):
    """
    标准 FJ 同步更新，复用你现有 S0 基线逻辑。
    """
    N_nodes = len(s_init)
    s = np.asarray(s_init, dtype=float)
    z = s.copy()

    w_self = np.where(stubborn_mask, self_weight_stubborn, self_weight_normal).astype(float)

    for step in range(1, max_steps + 1):
        z_new = z.copy()
        max_delta = 0.0

        for i in range(N_nodes):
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
# 五、指标函数（导出强/中占比时使用互斥三区间口径）
# ============================================================
def compute_group_shares(opinions: np.ndarray) -> Tuple[float, float, float]:
    x = np.asarray(opinions, dtype=float)
    x = np.clip(x, 0.0, 1.0)

    extreme_mask = (x < EXTREME_LOW) | (x > EXTREME_HIGH)
    moderate_mask = (x >= MODERATE_LOW) & (x <= MODERATE_HIGH)
    strong_mask = ~(extreme_mask | moderate_mask)

    extreme_ratio = float(np.mean(extreme_mask))
    strong_ratio = float(np.mean(strong_mask))
    moderate_ratio = float(np.mean(moderate_mask))

    total = extreme_ratio + strong_ratio + moderate_ratio
    if total > 0:
        extreme_ratio /= total
        strong_ratio /= total
        moderate_ratio /= total

    return extreme_ratio, strong_ratio, moderate_ratio



def compute_disagreement(x: np.ndarray, neighbors) -> float:
    x = np.asarray(x, dtype=float)
    total = 0.0
    m_edges = 0
    for i in range(len(x)):
        for j in neighbors[i]:
            if j > i:
                total += abs(x[i] - x[j])
                m_edges += 1
    return total / m_edges if m_edges > 0 else 0.0



def summarize_metrics(opinions: np.ndarray, neighbors) -> Dict[str, float]:
    variance = float(np.var(opinions))
    extreme_ratio, strong_ratio, moderate_neutral_ratio = compute_group_shares(opinions)
    disagreement = compute_disagreement(opinions, neighbors)
    return {
        "variance": variance,
        "extreme_ratio": extreme_ratio,
        "strong_ratio": strong_ratio,
        "moderate_neutral_ratio": moderate_neutral_ratio,
        "disagreement": disagreement,
    }


# ============================================================
# 六、S1：局部中立暴露（复用现有逻辑）
# ============================================================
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
    method: str = "degree_extremity",
    seed: int = 2025,
    candidate_mask: Optional[np.ndarray] = None,
    exclude_stubborn: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N_nodes = len(z_pre)
    deg = degree_array(neighbors)
    extremity = np.abs(z_pre - neutral_value)

    cand = np.arange(N_nodes, dtype=int)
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
    self_weight_normal: float = SELF_WEIGHT_NORMAL,
    self_weight_stubborn: float = SELF_WEIGHT_STUBBORN,
    neighbor_weight: float = NEIGHBOR_WEIGHT,
    max_steps: int = FJ_MAX_STEPS,
    tol: float = FJ_TOL,
):
    s_init = np.asarray(s_init, dtype=float)
    N_nodes = len(s_init)

    fixed_mask = np.asarray(fixed_mask, dtype=bool)
    stubborn_mask = np.asarray(stubborn_mask, dtype=bool)

    w_self = np.where(stubborn_mask, float(self_weight_stubborn), float(self_weight_normal)).astype(float)
    neigh_list = [np.asarray(list(neighbors[i]), dtype=int) for i in range(N_nodes)]
    deg = np.array([len(neigh_list[i]) for i in range(N_nodes)], dtype=float)
    denom = w_self + deg * float(neighbor_weight)

    z = s_init.copy()
    max_delta = np.inf

    for step in range(1, int(max_steps) + 1):
        z_eff = z.copy()
        z_eff[fixed_mask] = float(fixed_value)

        z_new = np.empty_like(z)
        for i in range(N_nodes):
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



def run_s1_with_budget(
    z_pre: np.ndarray,
    neighbors,
    stubborn_mask: np.ndarray,
    budget_k: int,
    *,
    neutral_value: float = S1_NEUTRAL_VALUE,
    selection_method: str = S1_SELECTION_METHOD,
    band=S1_LOCAL_BAND,
    side: str = S1_LOCAL_SIDE,
    seed: int = 2025,
):
    camp = local_camp_mask(z_pre, band=band, side=side)
    targets = select_targets(
        z_pre,
        neighbors,
        stubborn_mask,
        int(budget_k),
        neutral_value=neutral_value,
        method=selection_method,
        seed=seed,
        candidate_mask=camp,
        exclude_stubborn=True,
    )

    fixed_mask = np.zeros(len(z_pre), dtype=bool)
    fixed_mask[targets] = True

    z_post, step, max_delta, w_self = fj_update_to_convergence_expressed_neutral(
        s_init=z_pre,
        neighbors=neighbors,
        stubborn_mask=stubborn_mask,
        fixed_mask=fixed_mask,
        fixed_value=neutral_value,
        self_weight_normal=SELF_WEIGHT_NORMAL,
        self_weight_stubborn=SELF_WEIGHT_STUBBORN,
        neighbor_weight=NEIGHBOR_WEIGHT,
        max_steps=FJ_MAX_STEPS,
        tol=FJ_TOL,
    )
    return z_post, targets, step, max_delta, w_self


# ============================================================
# 七、S2：全局中立暴露（复用现有逻辑）
# ============================================================
def fj_update_to_convergence_global_neutral_exposure(
    s_init: np.ndarray,
    neighbors,
    stubborn_mask: np.ndarray,
    lam: float,
    neutral_value: float = S2_NEUTRAL_VALUE,
    self_weight_normal: float = SELF_WEIGHT_NORMAL,
    self_weight_stubborn: float = SELF_WEIGHT_STUBBORN,
    neighbor_weight: float = NEIGHBOR_WEIGHT,
    max_steps: int = FJ_MAX_STEPS,
    tol: float = FJ_TOL,
):
    """
    S2 = 对所有节点每轮都额外接收一个稳定中立媒体项。
    逻辑与你现有 S2 独立脚本一致。
    """
    s_init = np.asarray(s_init, dtype=float)
    stubborn_mask = np.asarray(stubborn_mask, dtype=bool)
    N_nodes = len(s_init)
    w_self = np.where(stubborn_mask, float(self_weight_stubborn), float(self_weight_normal)).astype(float)
    neigh_list = [np.asarray(list(neighbors[i]), dtype=int) for i in range(N_nodes)]
    deg = np.array([len(neigh_list[i]) for i in range(N_nodes)], dtype=float)
    denom = w_self + deg * float(neighbor_weight)

    z = s_init.copy()
    max_delta = np.inf
    lam = float(lam)

    for step in range(1, int(max_steps) + 1):
        fj_part = np.empty_like(z)
        for i in range(N_nodes):
            if deg[i] == 0:
                fj_part[i] = s_init[i]
            else:
                fj_part[i] = (
                    w_self[i] * s_init[i] +
                    float(neighbor_weight) * float(np.sum(z[neigh_list[i]]))
                ) / denom[i]

        z_new = (1.0 - lam) * fj_part + lam * float(neutral_value)
        max_delta = float(np.max(np.abs(z_new - z)))
        z = z_new
        if max_delta < float(tol):
            return z, step, max_delta, w_self

    return z, int(max_steps), max_delta, w_self


# ============================================================
# 八、S3：结构性异质暴露（复用现有逻辑）
# ============================================================
def ensure_list_neighbors(neighbors):
    return [sorted(list(set(nei))) for nei in neighbors]



def build_heterogeneous_network_from_base(
    base_neighbors,
    opinions,
    rewire_fraction=0.10,
    split=0.5,
    seed=2025,
):
    """
    复用你现有 S3 独立脚本中的结构重连逻辑：
    - 从同一个 S0 基线网络出发；
    - 删除同阵营边；
    - 补入跨阵营边；
    - 尽量保持总边数不变。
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

        neighbors[i].discard(j)
        neighbors[j].discard(i)
        created = False

        for _ in range(300):
            u = int(rng.choice(left_nodes))
            v = int(rng.choice(right_nodes))
            if u != v and (v not in neighbors[u]):
                neighbors[u].add(v)
                neighbors[v].add(u)
                created = True
                rewired_edge_count += 1
                break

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

        if not created:
            neighbors[i].add(j)
            neighbors[j].add(i)

    return ensure_list_neighbors(neighbors), int(rewired_edge_count)


# ============================================================
# 九、配对 Wilcoxon + Holm
# ============================================================
def holm_correction(p_values: List[float]) -> List[float]:
    """
    手动实现 Holm 校正。
    输入为同一指标下的一组原始 p 值；返回等长的校正后 p 值。
    """
    p = np.asarray(p_values, dtype=float)
    corrected = np.full_like(p, np.nan, dtype=float)

    valid_mask = np.isfinite(p)
    if not np.any(valid_mask):
        return corrected.tolist()

    valid_idx = np.where(valid_mask)[0]
    valid_p = p[valid_mask]
    m = len(valid_p)

    order = np.argsort(valid_p)
    sorted_p = valid_p[order]

    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, pval in enumerate(sorted_p, start=1):
        adj = (m - rank + 1) * pval
        adj = min(adj, 1.0)
        running_max = max(running_max, adj)
        adjusted_sorted[rank - 1] = running_max

    adjusted_valid = np.empty(m, dtype=float)
    adjusted_valid[order] = adjusted_sorted
    corrected[valid_idx] = adjusted_valid
    return corrected.tolist()



def paired_wilcoxon_safe(s0_values: List[float], group_values: List[float]) -> Dict[str, object]:
    s0 = np.asarray(s0_values, dtype=float)
    gp = np.asarray(group_values, dtype=float)

    valid = np.isfinite(s0) & np.isfinite(gp)
    s0 = s0[valid]
    gp = gp[valid]
    diff = gp - s0

    result = {
        "n_runs": int(len(diff)),
        "wilcoxon_statistic": float("nan"),
        "raw_p_value": float("nan"),
        "test_note": "",
    }

    if len(diff) == 0:
        result["test_note"] = "no_valid_pairs"
        return result

    if np.allclose(diff, 0.0, atol=1e-12):
        result["wilcoxon_statistic"] = 0.0
        result["raw_p_value"] = 1.0
        result["test_note"] = "all_zero_differences"
        return result

    try:
        try:
            res = wilcoxon(gp, s0, alternative="two-sided", zero_method="zsplit", method="auto")
        except TypeError:
            res = wilcoxon(gp, s0, alternative="two-sided", zero_method="zsplit")
        result["wilcoxon_statistic"] = float(res.statistic)
        result["raw_p_value"] = float(res.pvalue)
        result["test_note"] = "ok"
        return result
    except Exception as e1:
        # 兜底：去掉完全为 0 的差值再跑一次
        non_zero = ~np.isclose(diff, 0.0, atol=1e-12)
        if np.sum(non_zero) == 0:
            result["wilcoxon_statistic"] = 0.0
            result["raw_p_value"] = 1.0
            result["test_note"] = "all_zero_after_fallback"
            return result
        try:
            res = wilcoxon(diff[non_zero])
            result["n_runs"] = int(np.sum(non_zero))
            result["wilcoxon_statistic"] = float(res.statistic)
            result["raw_p_value"] = float(res.pvalue)
            result["test_note"] = f"fallback_non_zero_only: {e1}"
            return result
        except Exception as e2:
            result["test_note"] = f"wilcoxon_failed: {e1} | fallback_failed: {e2}"
            return result



def infer_direction(mean_diff: float, tol: float = 1e-12) -> str:
    if not np.isfinite(mean_diff):
        return "unknown"
    if mean_diff < -tol:
        return "lower_than_S0"
    if mean_diff > tol:
        return "higher_than_S0"
    return "no_change"



def perform_paired_stats_tests(run_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """
    对 9 个比较组分别相对 S0 做配对 Wilcoxon；
    同一指标下再做 Holm 校正。
    """
    if pd is None:
        raise ImportError("本脚本当前需要 pandas 进行统计表整理。")

    if not run_rows:
        return []

    df = pd.DataFrame(run_rows)
    stats_rows: List[Dict[str, object]] = []

    for metric in STAT_METRICS:
        metric_rows = []

        for group in STAT_COMPARISONS:
            sub = df[df["group"].isin(["S0", group])][["run_id", "group", metric]].copy()
            pivot = sub.pivot(index="run_id", columns="group", values=metric)

            if "S0" not in pivot.columns or group not in pivot.columns:
                row = {
                    "metric": metric,
                    "comparison": f"{group}_vs_S0",
                    "n_runs": 0,
                    "s0_mean": float("nan"),
                    "s0_median": float("nan"),
                    "group_mean": float("nan"),
                    "group_median": float("nan"),
                    "mean_diff": float("nan"),
                    "median_diff": float("nan"),
                    "wilcoxon_statistic": float("nan"),
                    "raw_p_value": float("nan"),
                    "holm_corrected_p": float("nan"),
                    "significant_0_05": False,
                    "direction": "unknown",
                    "test_note": "missing_group_or_s0",
                }
                metric_rows.append(row)
                continue

            s0_values = pivot["S0"].to_numpy(dtype=float)
            group_values = pivot[group].to_numpy(dtype=float)
            valid = np.isfinite(s0_values) & np.isfinite(group_values)
            s0_valid = s0_values[valid]
            gp_valid = group_values[valid]
            diff_valid = gp_valid - s0_valid

            test_res = paired_wilcoxon_safe(s0_valid.tolist(), gp_valid.tolist())

            row = {
                "metric": metric,
                "comparison": f"{group}_vs_S0",
                "n_runs": int(len(diff_valid)),
                "s0_mean": float(np.mean(s0_valid)) if len(s0_valid) else float("nan"),
                "s0_median": float(np.median(s0_valid)) if len(s0_valid) else float("nan"),
                "group_mean": float(np.mean(gp_valid)) if len(gp_valid) else float("nan"),
                "group_median": float(np.median(gp_valid)) if len(gp_valid) else float("nan"),
                "mean_diff": float(np.mean(diff_valid)) if len(diff_valid) else float("nan"),
                "median_diff": float(np.median(diff_valid)) if len(diff_valid) else float("nan"),
                "wilcoxon_statistic": test_res["wilcoxon_statistic"],
                "raw_p_value": test_res["raw_p_value"],
                "holm_corrected_p": float("nan"),
                "significant_0_05": False,
                "direction": infer_direction(float(np.mean(diff_valid)) if len(diff_valid) else float("nan")),
                "test_note": test_res["test_note"],
            }
            metric_rows.append(row)

        raw_p_values = [row["raw_p_value"] for row in metric_rows]
        holm_p = holm_correction(raw_p_values)
        for row, p_corr in zip(metric_rows, holm_p):
            row["holm_corrected_p"] = p_corr
            row["significant_0_05"] = bool(np.isfinite(p_corr) and p_corr < 0.05)

        stats_rows.extend(metric_rows)

    return stats_rows


# ============================================================
# 十、单次 run 与 30 次重复总控
# ============================================================
@dataclass
class RunSeeds:
    run_id: int
    seed_stage_a: int
    seed_network: int
    seed_s1_base: int
    seed_s3_base: int



def make_run_seeds(run_id: int, master_seed: int = MASTER_SEED) -> RunSeeds:
    base = master_seed + run_id * 1000
    return RunSeeds(
        run_id=run_id,
        seed_stage_a=base + 11,
        seed_network=base + 23,
        seed_s1_base=base + 37,
        seed_s3_base=base + 53,
    )



def build_run_result_row(
    run_id: int,
    group: str,
    seeds: RunSeeds,
    opinions: np.ndarray,
    neighbors,
) -> Dict[str, object]:
    metrics = summarize_metrics(opinions, neighbors)
    return {
        "run_id": int(run_id),
        "group": group,
        "seed_f0": int(seeds.seed_stage_a),
        "seed_network": int(seeds.seed_network),
        "variance": float(metrics["variance"]),
        "extreme_ratio": float(metrics["extreme_ratio"]),
        "strong_ratio": float(metrics["strong_ratio"]),
        "moderate_neutral_ratio": float(metrics["moderate_neutral_ratio"]),
        "disagreement": float(metrics["disagreement"]),
    }



def run_single_experiment(run_id: int, *, verbose: bool = False) -> List[Dict[str, object]]:
    seeds = make_run_seeds(run_id)
    run_rows: List[Dict[str, object]] = []

    if verbose:
        print(f"\n========== Run {run_id:02d} 开始 ==========")
        print(f"seed_stage_a={seeds.seed_stage_a}, seed_network={seeds.seed_network}")

    # ---------- Stage A：共同初态 F0 ----------
    stage_a_out = enhanced_polarization_model_seeded(
        seeds.seed_stage_a,
        max_steps=STAGE_A_MAX_STEPS,
        verbose=False,
    )
    z_pre = np.asarray(stage_a_out[1], dtype=float)
    stubborn_mask = np.asarray(stage_a_out[7], dtype=bool)

    # ---------- 共同基线网络 ----------
    neighbors_base = watts_strogatz_neighbors(N, WS_K, WS_P, seed=seeds.seed_network)

    # ---------- S0 ----------
    z_s0, _, _, _ = fj_update_to_convergence(
        s_init=z_pre,
        neighbors=neighbors_base,
        stubborn_mask=stubborn_mask,
        self_weight_normal=SELF_WEIGHT_NORMAL,
        self_weight_stubborn=SELF_WEIGHT_STUBBORN,
        neighbor_weight=NEIGHBOR_WEIGHT,
        max_steps=FJ_MAX_STEPS,
        tol=FJ_TOL,
    )
    run_rows.append(build_run_result_row(run_id, "S0", seeds, z_s0, neighbors_base))

    # ---------- S1：low/mid/high ----------
    for idx, (group, budget_k) in enumerate(S1_BUDGETS.items(), start=1):
        z_post, _, _, _, _ = run_s1_with_budget(
            z_pre,
            neighbors_base,
            stubborn_mask,
            budget_k,
            neutral_value=S1_NEUTRAL_VALUE,
            selection_method=S1_SELECTION_METHOD,
            band=S1_LOCAL_BAND,
            side=S1_LOCAL_SIDE,
            seed=seeds.seed_s1_base + idx,
        )
        run_rows.append(build_run_result_row(run_id, group, seeds, z_post, neighbors_base))

    # ---------- S2：low/mid/high ----------
    for group, lam in S2_LAMBDAS.items():
        z_post, _, _, _ = fj_update_to_convergence_global_neutral_exposure(
            s_init=z_pre,
            neighbors=neighbors_base,
            stubborn_mask=stubborn_mask,
            lam=lam,
            neutral_value=S2_NEUTRAL_VALUE,
            self_weight_normal=SELF_WEIGHT_NORMAL,
            self_weight_stubborn=SELF_WEIGHT_STUBBORN,
            neighbor_weight=NEIGHBOR_WEIGHT,
            max_steps=FJ_MAX_STEPS,
            tol=FJ_TOL,
        )
        run_rows.append(build_run_result_row(run_id, group, seeds, z_post, neighbors_base))

    # ---------- S3：low/mid/high ----------
    for idx, (group, frac) in enumerate(S3_REWIRE_FRACTIONS.items(), start=1):
        neighbors_s3, _ = build_heterogeneous_network_from_base(
            base_neighbors=neighbors_base,
            opinions=z_pre,
            rewire_fraction=frac,
            split=0.5,
            seed=seeds.seed_s3_base + idx,
        )
        z_post, _, _, _ = fj_update_to_convergence(
            s_init=z_pre,
            neighbors=neighbors_s3,
            stubborn_mask=stubborn_mask,
            self_weight_normal=SELF_WEIGHT_NORMAL,
            self_weight_stubborn=SELF_WEIGHT_STUBBORN,
            neighbor_weight=NEIGHBOR_WEIGHT,
            max_steps=FJ_MAX_STEPS,
            tol=FJ_TOL,
        )
        run_rows.append(build_run_result_row(run_id, group, seeds, z_post, neighbors_s3))

    if verbose:
        print(f"Run {run_id:02d} 完成。")
    return run_rows



def run_repeated_experiments(n_runs: int = N_RUNS, *, verbose: bool = True) -> List[Dict[str, object]]:
    all_rows: List[Dict[str, object]] = []

    for run_id in range(1, n_runs + 1):
        try:
            run_rows = run_single_experiment(run_id, verbose=False)
            all_rows.extend(run_rows)

            # 简洁摘要
            s0_row = next((r for r in run_rows if r["group"] == "S0"), None)
            if verbose and s0_row is not None:
                print(
                    f"[Run {run_id:02d}/{n_runs}] "
                    f"S0 variance={s0_row['variance']:.4f}, "
                    f"S0 extreme_ratio={s0_row['extreme_ratio']:.4f}"
                )
        except Exception as e:
            print(f"[WARNING] Run {run_id:02d} 失败：{e}")
            traceback.print_exc()

    return all_rows


# ============================================================
# 十一、导出与控制台摘要
# ============================================================
def export_csv(rows: List[Dict[str, object]], filepath: str) -> None:
    ensure_dir(os.path.dirname(filepath))
    if not rows:
        with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
            f.write("")
        return

    if pd is not None:
        pd.DataFrame(rows).to_csv(filepath, index=False, encoding="utf-8-sig")
        return

    fieldnames = list(rows[0].keys())
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def print_group_summary(run_rows: List[Dict[str, object]]) -> None:
    if pd is None:
        print("[提示] pandas 不可用，略过分组摘要打印。")
        return

    df = pd.DataFrame(run_rows)
    print("\n================ 30 次重复的组别摘要 ================")
    for group in GROUP_ORDER:
        sub = df[df["group"] == group]
        if sub.empty:
            print(f"{group:<8} | 无结果")
            continue
        var_mean = sub["variance"].mean()
        var_median = sub["variance"].median()
        ext_mean = sub["extreme_ratio"].mean()
        ext_median = sub["extreme_ratio"].median()
        print(
            f"{group:<8} | "
            f"variance 均值/中位数 = {var_mean:.4f} / {var_median:.4f} | "
            f"extreme_ratio 均值/中位数 = {ext_mean:.4f} / {ext_median:.4f}"
        )



def print_stats_summary(stats_rows: List[Dict[str, object]]) -> None:
    print("\n================ 配对 Wilcoxon + Holm 摘要 ================")
    for row in stats_rows:
        raw_p = row["raw_p_value"]
        holm_p = row["holm_corrected_p"]
        raw_p_text = f"{raw_p:.6g}" if np.isfinite(raw_p) else "nan"
        holm_p_text = f"{holm_p:.6g}" if np.isfinite(holm_p) else "nan"
        print(
            f"{row['comparison']:<14} | {row['metric']:<13} | "
            f"raw_p={raw_p_text:<10} | holm_p={holm_p_text:<10} | "
            f"sig={str(row['significant_0_05']):<5} | {row['direction']}"
        )


# ============================================================
# 十二、主程序
# ============================================================
def main():
    ensure_dir(OUTPUT_DIR)

    print("开始执行：30 次重复仿真 + S1–S3 相对 S0 的配对 Wilcoxon 检验")
    print("统计单位：完整 run（不是节点）")
    print(f"输出目录：{OUTPUT_DIR}")

    run_rows = run_repeated_experiments(n_runs=N_RUNS, verbose=True)
    export_csv(run_rows, RUN_LEVEL_CSV)

    stats_rows = perform_paired_stats_tests(run_rows)
    export_csv(stats_rows, STATS_CSV)

    print_group_summary(run_rows)
    print_stats_summary(stats_rows)

    print("\n================ 输出文件 ================")
    print(RUN_LEVEL_CSV)
    print(STATS_CSV)


if __name__ == "__main__":
    main()
