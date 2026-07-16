# -*- coding: utf-8 -*-
"""
S2 全局中立暴露（仅保留 S2 的独立执行路径）
========================================================
补丁目标：
1) 从原 S0/S1/S2 混合脚本中拆出 S2，仅保留全局中立广播；
2) 优先复用原项目中的 S0_FJ.py；
3) 若本地缺失 S0_FJ.py，则自动使用“本地 Stage A 文件”或“回退生成”继续运行，避免直接报错；
4) 只输出论文所需：图5-7 ~ 图5-10、表5-2。

运行优先级：
- 第一优先：复用 S0_FJ.py 中的 Stage A / S0 / 网络 / 指标函数
- 第二优先：读取当前目录已保存的 stage_a_output.npz / z_pre.npy / stubborn_mask.npy
- 第三优先：在代码内生成一个近似双峰共同初态（仅作为兜底）

说明：
- 若进入“兜底生成”路径，结果会与原项目 Stage A 有差异；
- 但脚本可正常运行，不会再因缺失 S0_FJ.py 而中断。
"""

from __future__ import annotations
import os
import sys
import csv
import importlib.util
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

try:
    import pandas as pd
except Exception:
    pd = None


# ===== PATCH START: S2 split =====
ROOT = Path(__file__).resolve().parent

# -----------------------------
# 统一配置（仅当原项目未提供时启用）
# -----------------------------
N_FALLBACK = 1000
WS_K = 10
WS_P = 0.10
WS_SEED = 123
SELF_WEIGHT_NORMAL = 150.0
SELF_WEIGHT_STUBBORN = 300.0
NEIGHBOR_WEIGHT = 0.5
MAX_STEPS = 100
TOL = 1e-6
NEUTRAL_VALUE = 0.5

# S2 三档暴露度
S2_LAMBDAS = {
    "S2-low": 0.05,
    "S2-mid": 0.10,
    "S2-high": 0.15,
}

# 统一群体构成阈值（仅在原项目缺少 compute_metrics 时启用）
EXTREME_BAND = (0.0, 0.20, 0.80, 1.0)   # 与S1完全一致：左[0,0.20)，右(0.80,1]
STRONG_BAND_LEFT = (0.20, 0.40)      # 与S1完全一致：左[0.20,0.40)
STRONG_BAND_RIGHT = (0.60, 0.80)     # 与S1完全一致：右(0.60,0.80]
MODERATE_BAND = (0.40, 0.60)         # 与S1完全一致：[0.40,0.60]

# Figure S5 composition style, copied exactly from Figure S12.
CATEGORY_ORDER = ["Extreme", "Strong", "Moderate/neutral"]
GROUP_COLORS = {
    "Extreme": "#E45756",
    "Strong": "#F2CF5B",
    "Moderate/neutral": "#72B7B2",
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


def _load_module_from_candidates(candidates):
    search_roots = [
        ROOT,
        Path(r"C:\Users\柏秀佩\PycharmProjects\画图"),
    ]
    for search_root in search_roots:
        for name in candidates:
            f = search_root / name
            if f.exists() and f.is_file():
                spec = importlib.util.spec_from_file_location(f.stem, str(f))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod, str(f)
    return None, None


_S0_MOD, _S0_FILE = _load_module_from_candidates([
    "S0_FJ.py",
    "s0_fj.py",
    "S0-FJ.py",
    "S0 FJ.py",
])


# -----------------------------
# 通用工具
# -----------------------------
def watts_strogatz_neighbors(n: int, k: int, p: float, seed: int = 123):
    """若原项目有同名函数，则优先复用；否则用本地实现。"""
    if _S0_MOD is not None and hasattr(_S0_MOD, "watts_strogatz_neighbors"):
        return _S0_MOD.watts_strogatz_neighbors(n, k, p, seed=seed)

    rng = np.random.default_rng(seed)
    k = int(k)
    if k % 2 != 0:
        raise ValueError("WS 网络要求 k 为偶数。")
    if k >= n:
        raise ValueError("WS 网络要求 k < n。")

    neighbors = [set() for _ in range(n)]
    half = k // 2

    # 先构造规则环
    for i in range(n):
        for d in range(1, half + 1):
            j = (i + d) % n
            neighbors[i].add(j)
            neighbors[j].add(i)

    # 再按 WS 规则重连“顺时针边”
    for i in range(n):
        for d in range(1, half + 1):
            j = (i + d) % n
            if i < j and rng.random() < p:
                # 移除旧边
                neighbors[i].discard(j)
                neighbors[j].discard(i)

                forbidden = set(neighbors[i]) | {i}
                candidates = [x for x in range(n) if x not in forbidden]
                new_j = int(rng.choice(candidates))
                neighbors[i].add(new_j)
                neighbors[new_j].add(i)

    return neighbors


def degree_array(neighbors) -> np.ndarray:
    return np.array([len(neighbors[i]) for i in range(len(neighbors))], dtype=float)


# -----------------------------
# Stage A / 共同初态：优先复用原项目
# -----------------------------
def _search_stage_a_files():
    candidates = [
        ROOT / "stage_a_output.npz",
        ROOT / "z_pre.npy",
        ROOT / "z_pre.npz",
        ROOT / "stage_a.npz",
    ]
    return [p for p in candidates if p.exists()]


def _fallback_generate_stage_a(n: int = N_FALLBACK, seed: int = 2025):
    """
    兜底共同初态：生成近似双峰 U 型分布 + 少量顽固者。
    仅在缺失原项目 S0_FJ 与本地 Stage A 文件时启用。
    """
    rng = np.random.default_rng(seed)

    n_left = n // 2
    n_right = n - n_left

    left = rng.beta(2.2, 8.5, size=n_left)
    right = rng.beta(8.5, 2.2, size=n_right)
    z_pre = np.concatenate([left, right])
    rng.shuffle(z_pre)

    # 少量极端顽固者：默认 10%
    stubborn_mask = np.zeros(n, dtype=bool)
    stubborn_idx = rng.choice(np.arange(n), size=max(1, int(0.10 * n)), replace=False)
    stubborn_mask[stubborn_idx] = True
    return z_pre.astype(float), stubborn_mask


def load_common_initial_state():
    """
    返回：z_pre, stubborn_mask, source_desc
    """
    # 1) 优先复用 S0_FJ enhanced_polarization_model
    if _S0_MOD is not None and hasattr(_S0_MOD, "enhanced_polarization_model"):
        out = _S0_MOD.enhanced_polarization_model()
        z_pre = np.asarray(out[1], dtype=float)
        stubborn_mask = np.asarray(out[7], dtype=bool)
        return z_pre, stubborn_mask, f"复用 {_S0_FILE}: enhanced_polarization_model()"

    # 2) 读取本地 Stage A 文件
    stage_files = _search_stage_a_files()
    for f in stage_files:
        try:
            if f.suffix.lower() == ".npy" and f.name == "z_pre.npy":
                z_pre = np.asarray(np.load(f), dtype=float)
                sm = ROOT / "stubborn_mask.npy"
                if sm.exists():
                    stubborn_mask = np.asarray(np.load(sm), dtype=bool)
                else:
                    stubborn_mask = np.zeros(len(z_pre), dtype=bool)
                return z_pre, stubborn_mask, f"读取本地 {f.name} / stubborn_mask.npy"

            obj = np.load(f, allow_pickle=True)
            files = set(getattr(obj, "files", []))
            if "z_pre" in files:
                z_pre = np.asarray(obj["z_pre"], dtype=float)
                if "stubborn_mask" in files:
                    stubborn_mask = np.asarray(obj["stubborn_mask"], dtype=bool)
                else:
                    stubborn_mask = np.zeros(len(z_pre), dtype=bool)
                return z_pre, stubborn_mask, f"读取本地 {f.name}"
        except Exception:
            pass

    # 3) 最后兜底生成
    z_pre, stubborn_mask = _fallback_generate_stage_a()
    return z_pre, stubborn_mask, "未找到 S0_FJ / Stage A 文件，已启用兜底双峰共同初态"


# -----------------------------
# 指标函数：优先复用原项目
# -----------------------------
def compute_metrics(x: np.ndarray):
    """
    返回 var, extreme_share, strong_share, moderate_share。

    ===== PATCH START: unified S1/S2 zone definition =====
    这里不再复用 S0_FJ.py 中可能存在的 compute_metrics()，
    因为其 Strong_share 口径可能是“强倾向及以上”或“非中部”，
    会与 S1 图5-4 当前采用的互斥三区间定义不一致。

    本函数强制使用与 S1 完全一致的互斥三分类：
    - Extreme: [0.00, 0.20) 和 (0.80, 1.00]
    - Strong: [0.20, 0.40) 和 (0.60, 0.80]
    - ModerateNeutral: [0.40, 0.60]

    三类互斥且覆盖完整，因此三项占比之和应为 1。
    ===== PATCH END =====
    """
    x = np.asarray(x, dtype=float)
    x = np.clip(x, 0.0, 1.0)

    var = float(np.var(x))
    extreme_mask = ((x >= 0.0) & (x < 0.20)) | ((x > 0.80) & (x <= 1.0))
    strong_mask = ((x >= 0.20) & (x < 0.40)) | ((x > 0.60) & (x <= 0.80))
    moderate_mask = (x >= 0.40) & (x <= 0.60)

    extreme = float(np.mean(extreme_mask))
    strong = float(np.mean(strong_mask))
    moderate = float(np.mean(moderate_mask))

    total = extreme + strong + moderate
    if not np.isclose(total, 1.0, atol=1e-8):
        raise ValueError(f"S2 三区间占比之和不为1，当前为 {total:.10f}，请检查阈值定义。")

    return var, extreme, strong, moderate


def mad_to_05(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.mean(np.abs(x - 0.5)))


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


def classify_modality(x: np.ndarray, bins: int = 30) -> str:
    """
    简化判定：用于表5-2的定性辅助列。
    """
    hist, edges = np.histogram(np.asarray(x, dtype=float), bins=bins, range=(0, 1), density=True)
    centers = (edges[:-1] + edges[1:]) / 2

    left_mask = centers < 0.35
    center_mask = (centers >= 0.40) & (centers <= 0.60)
    right_mask = centers > 0.65

    left_peak = float(hist[left_mask].max()) if np.any(left_mask) else 0.0
    center_peak = float(hist[center_mask].max()) if np.any(center_mask) else 0.0
    right_peak = float(hist[right_mask].max()) if np.any(right_mask) else 0.0

    if left_peak > center_peak * 1.10 and right_peak > center_peak * 1.10:
        return "Bimodal"
    if center_peak >= max(left_peak, right_peak):
        return "Center-heavy"
    return "Mixed"


def compute_metrics_full(x: np.ndarray, neighbors):
    var, extreme, strong, moderate = compute_metrics(x)
    mad = mad_to_05(x)
    dis = compute_disagreement(x, neighbors)
    modality = classify_modality(x)
    return {
        "Variance": var,
        "MAD_to_0.5": mad,
        "Extreme_share": extreme,
        "Strong_share": strong,
        "ModerateNeutral_share": moderate,
        "Disagreement": dis,
        "Modality": modality,
    }

def opinion_category_codes(x: np.ndarray) -> np.ndarray:
    """
    统一使用与表5-2 / 图5-8 / 图5-9相同、且与 S1 完全一致的三分类口径：
    0=Extreme, 1=Strong, 2=ModerateNeutral
    """
    x = np.asarray(x, dtype=float)
    x = np.clip(x, 0.0, 1.0)
    codes = np.ones(len(x), dtype=int)

    extreme_mask = ((x >= 0.0) & (x < 0.20)) | ((x > 0.80) & (x <= 1.0))
    moderate_mask = (x >= 0.40) & (x <= 0.60)

    codes[extreme_mask] = 0
    codes[moderate_mask] = 2
    return codes


def transition_matrix(z_pre: np.ndarray, z_post: np.ndarray) -> np.ndarray:
    """
    行归一化迁移矩阵：行=初态类别，列=终态类别
    与图5-8 / 表5-2完全使用同一阈值口径，避免统计不一致。
    """
    pre_codes = opinion_category_codes(z_pre)
    post_codes = opinion_category_codes(z_post)

    mat = np.zeros((3, 3), dtype=float)
    for i in range(3):
        row_mask = (pre_codes == i)
        n_i = int(np.sum(row_mask))
        if n_i == 0:
            continue
        for j in range(3):
            mat[i, j] = float(np.sum(row_mask & (post_codes == j))) / n_i
    return mat



# -----------------------------
# FJ：优先复用原项目；没有则本地实现
# -----------------------------
def fj_update_to_convergence(
    s_init: np.ndarray,
    neighbors,
    stubborn_mask: np.ndarray,
    self_weight_normal: float = SELF_WEIGHT_NORMAL,
    self_weight_stubborn: float = SELF_WEIGHT_STUBBORN,
    neighbor_weight: float = NEIGHBOR_WEIGHT,
    max_steps: int = MAX_STEPS,
    tol: float = TOL,
):
    if _S0_MOD is not None and hasattr(_S0_MOD, "fj_update_to_convergence"):
        return _S0_MOD.fj_update_to_convergence(
            s_init=s_init,
            neighbors=neighbors,
            stubborn_mask=stubborn_mask,
            self_weight_normal=self_weight_normal,
            self_weight_stubborn=self_weight_stubborn,
            neighbor_weight=neighbor_weight,
            max_steps=max_steps,
            tol=tol,
        )

    s_init = np.asarray(s_init, dtype=float)
    stubborn_mask = np.asarray(stubborn_mask, dtype=bool)
    n = len(s_init)
    w_self = np.where(stubborn_mask, float(self_weight_stubborn), float(self_weight_normal)).astype(float)
    neigh_list = [np.asarray(list(neighbors[i]), dtype=int) for i in range(n)]
    deg = np.array([len(neigh_list[i]) for i in range(n)], dtype=float)
    denom = w_self + deg * float(neighbor_weight)

    z = s_init.copy()
    max_delta = np.inf
    for step in range(1, int(max_steps) + 1):
        z_new = np.empty_like(z)
        for i in range(n):
            if deg[i] == 0:
                z_new[i] = s_init[i]
            else:
                z_new[i] = (w_self[i] * s_init[i] + float(neighbor_weight) * float(np.sum(z[neigh_list[i]]))) / denom[i]
        max_delta = float(np.max(np.abs(z_new - z)))
        z = z_new
        if max_delta < float(tol):
            return z, step, max_delta, w_self
    return z, int(max_steps), max_delta, w_self


# -----------------------------
# S2：全局中立暴露
# -----------------------------
def fj_update_to_convergence_global_neutral_exposure(
    s_init: np.ndarray,
    neighbors,
    stubborn_mask: np.ndarray,
    lam: float,
    neutral_value: float = NEUTRAL_VALUE,
    self_weight_normal: float = SELF_WEIGHT_NORMAL,
    self_weight_stubborn: float = SELF_WEIGHT_STUBBORN,
    neighbor_weight: float = NEIGHBOR_WEIGHT,
    max_steps: int = MAX_STEPS,
    tol: float = TOL,
):
    """
    S2 = 全局中立暴露（对所有节点每轮都额外接收一个稳定中立媒体项）

    实现口径：
    1) 先按标准 FJ 得到本轮社会互动后的更新值 fj_part；
    2) 再做全局中立广播混合：
         z_i(t+1) = (1 - lam) * fj_part_i(t+1) + lam * 0.5

    解释：
    - lam 直接表示广播暴露强度，便于 low/mid/high 三档形成清晰递进；
    - 不改固有意见 s_i；
    - 不改网络；
    - 不做局部定向；
    - 对所有节点同形式生效。
    """
    s_init = np.asarray(s_init, dtype=float)
    stubborn_mask = np.asarray(stubborn_mask, dtype=bool)
    n = len(s_init)
    w_self = np.where(stubborn_mask, float(self_weight_stubborn), float(self_weight_normal)).astype(float)
    neigh_list = [np.asarray(list(neighbors[i]), dtype=int) for i in range(n)]
    deg = np.array([len(neigh_list[i]) for i in range(n)], dtype=float)
    denom = w_self + deg * float(neighbor_weight)

    z = s_init.copy()
    max_delta = np.inf
    lam = float(lam)

    for step in range(1, int(max_steps) + 1):
        fj_part = np.empty_like(z)
        for i in range(n):
            if deg[i] == 0:
                fj_part[i] = s_init[i]
            else:
                fj_part[i] = (w_self[i] * s_init[i] + float(neighbor_weight) * float(np.sum(z[neigh_list[i]]))) / denom[i]

        z_new = (1.0 - lam) * fj_part + lam * float(neutral_value)
        max_delta = float(np.max(np.abs(z_new - z)))
        z = z_new
        if max_delta < float(tol):
            return z, step, max_delta, w_self

    return z, int(max_steps), max_delta, w_self


# -----------------------------
# S2 运行与表格
# -----------------------------
def print_group_summary(name: str, metrics: dict):
    print(f"\n================ {name} ================")
    print(f"Variance                = {metrics['Variance']:.6f}")
    print(f"MAD_to_0.5              = {metrics['MAD_to_0.5']:.6f}")
    print(f"Extreme_share           = {metrics['Extreme_share']:.4f}")
    print(f"Strong_share            = {metrics['Strong_share']:.4f}")
    print(f"ModerateNeutral_share   = {metrics['ModerateNeutral_share']:.4f}")
    print(f"Disagreement            = {metrics['Disagreement']:.6f}")
    print(f"Modality                = {metrics['Modality']}")


def build_s2_metrics_table(results: dict, neighbors):
    rows = []
    order = ["S0", "S2-low", "S2-mid", "S2-high"]
    for name in order:
        x = np.asarray(results[name], dtype=float)
        m = compute_metrics_full(x, neighbors)
        rows.append({
            "Group": name,
            "Variance": m["Variance"],
            "MAD_to_0.5": m["MAD_to_0.5"],
            "Extreme_share": m["Extreme_share"],
            "Strong_share": m["Strong_share"],
            "ModerateNeutral_share": m["ModerateNeutral_share"],
            "Modality": m["Modality"],
        })
    if pd is not None:
        return pd.DataFrame(rows)
    return rows


# -----------------------------
# 作图（统一为接近 S1 的风格：白底、蓝色系主色、中文标题、浅网格）
# -----------------------------
S2_MAIN_BLUE = "#6F8FAF"      # 低饱和蓝灰，贴近 S1
S2_LIGHT_BLUE = "#D9E5F2"     # 浅蓝灰
S2_MID_BLUE = "#A9BED6"       # 中间层蓝灰
S2_DARK_BLUE = "#4E6E8E"      # 深蓝灰
S2_REF_BLUE = "#5B84B1"       # 0.5 参考线


def _style_axes(ax):
    ax.set_xlim(0, 1)
    ax.set_facecolor("white")
    ax.grid(axis="y", alpha=0.18, linestyle="--", linewidth=0.6)
    ax.spines["top"].set_alpha(0.35)
    ax.spines["right"].set_alpha(0.35)
    ax.axvline(0.5, color=S2_REF_BLUE, linestyle="--", linewidth=0.9, alpha=0.9, zorder=3)


def _style_bar_container(ax):
    ax.set_facecolor("white")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.spines["top"].set_alpha(0.35)
    ax.spines["right"].set_alpha(0.35)



def plot_s2_distribution_compare(results: dict, outpath: Path, bins: int = 20):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    order = ["S0", "S2-low", "S2-mid", "S2-high"]
    for ax, name in zip(axes.flatten(), order):
        ax.hist(
            np.asarray(results[name]), bins=bins, range=(0, 1), density=True,
            alpha=0.95, color=S2_MAIN_BLUE, edgecolor="black", linewidth=0.6
        )
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Opinion")
        ax.set_ylabel("Density")
        _style_axes(ax)
    fig.suptitle("图5-7  S2 不同暴露度下的终态意见分布对比", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outpath, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)



def plot_s2_composition_change(results: dict, outpath: Path):
    order = ["S0", "S2-low", "S2-mid", "S2-high"]
    display_labels = ["S0", "S2-low", "S2-medium", "S2-high"]
    ext, strong, moderate = [], [], []
    for name in order:
        var, e, s, m = compute_metrics(np.asarray(results[name]))
        ext.append(e)
        strong.append(s)
        moderate.append(m)

    ext = np.asarray(ext, dtype=float)
    strong = np.asarray(strong, dtype=float)
    moderate = np.asarray(moderate, dtype=float)
    totals = ext + strong + moderate
    if not np.allclose(totals, 1.0, atol=1e-8):
        raise ValueError(
            "Each stacked bar must sum to 1.0; observed totals: "
            + np.array2string(totals, precision=10)
        )

    style = COMPOSITION_FIGURE_STYLE
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=style["figsize"])
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(
        axis="y",
        color=style["grid_color"],
        linestyle=style["grid_linestyle"],
        linewidth=style["grid_linewidth"],
        alpha=style["grid_alpha"],
    )

    width = style["bar_width"]
    ax.bar(
        x, ext, width=width,
        color=GROUP_COLORS["Extreme"],
        edgecolor=style["edgecolor"],
        linewidth=style["edge_linewidth"],
        label="Extreme", zorder=3,
    )
    ax.bar(
        x, strong, width=width, bottom=ext,
        color=GROUP_COLORS["Strong"],
        edgecolor=style["edgecolor"],
        linewidth=style["edge_linewidth"],
        label="Strong", zorder=3,
    )
    ax.bar(
        x, moderate, width=width,
        bottom=ext + strong,
        color=GROUP_COLORS["Moderate/neutral"],
        edgecolor=style["edgecolor"],
        linewidth=style["edge_linewidth"],
        label="Moderate/neutral", zorder=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(display_labels)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xlabel("Group", fontsize=style["label_fontsize"], labelpad=8)
    ax.set_ylabel("Proportion", fontsize=style["label_fontsize"], labelpad=8)
    ax.tick_params(axis="both", labelsize=style["tick_fontsize"])
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        fontsize=style["legend_fontsize"],
        borderaxespad=0.0,
    )

    fig.subplots_adjust(left=0.11, right=0.78, bottom=0.14, top=0.97)
    outpath = Path(outpath)
    png_path = outpath.with_suffix(".png")
    pdf_path = outpath.with_suffix(".pdf")
    fig.savefig(
        png_path,
        dpi=style["png_dpi"],
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, pdf_path]



def plot_s2_mid_migration(z_pre: np.ndarray, z_post: np.ndarray, outpath: Path):
    labels = ["Extreme", "Strong", "Moderate/neutral"]
    mat = transition_matrix(z_pre, z_post)
    # transition_matrix remains row=initial and column=final.  Transpose only
    # for display so the requested axes are x=initial and y=final.
    display_mat = mat.T

    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    im = ax.imshow(display_mat, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), labels=labels)
    ax.set_yticks(range(3), labels=labels)
    ax.set_xlabel("Initial category", fontsize=11, labelpad=8)
    ax.set_ylabel("Final category under S2-medium", fontsize=11, labelpad=8)
    ax.tick_params(axis="both", labelsize=10)

    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{display_mat[i, j]:.2f}",
                ha="center", va="center", color="black", fontsize=11,
            )

    for spine in ax.spines.values():
        spine.set_alpha(0.35)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Row-normalized proportion", fontsize=10, labelpad=8)
    cbar.ax.tick_params(labelsize=9)
    cbar.outline.set_linewidth(0.6)

    fig.tight_layout()
    outpath = Path(outpath)
    png_path = outpath.with_suffix(".png")
    pdf_path = outpath.with_suffix(".pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, pdf_path]



def plot_s2_lambda_metrics(results: dict, outpath: Path, neighbors):
    lambdas = [0.05, 0.10, 0.15]
    groups = ["S2-low", "S2-mid", "S2-high"]
    variances = []
    mads = []
    for g in groups:
        met = compute_metrics_full(np.asarray(results[g]), neighbors)
        variances.append(met["Variance"])
        mads.append(met["MAD_to_0.5"])

    s0_met = compute_metrics_full(np.asarray(results["S0"]), neighbors)

    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(lambdas, variances, marker="o", markersize=7, linewidth=2.0, color=S2_DARK_BLUE, label="Variance")
    ax.plot(lambdas, mads, marker="o", markersize=7, linewidth=2.0, color=S2_MID_BLUE, label="MAD_to_0.5")

    ax.axhline(s0_met["Variance"], color=S2_DARK_BLUE, linestyle="--", linewidth=1.1, alpha=0.85)
    ax.axhline(s0_met["MAD_to_0.5"], color=S2_MID_BLUE, linestyle="--", linewidth=1.1, alpha=0.85)

    ax.set_xticks(lambdas)
    ax.set_xlabel("λ")
    ax.set_ylabel("Metric value")
    ax.set_title("S2 Metric Shift Across Exposure Levels", fontsize=13)
    _style_bar_container(ax)
    ax.legend(frameon=True, loc="center right")

    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# -----------------------------
# 主程序：只保留 S2 路径
# -----------------------------
def main():
    print("\n===== S2 全局中立暴露：独立补丁版 =====")
    if _S0_MOD is not None:
        print(f"[依赖] 已找到并复用原项目文件：{_S0_FILE}")
    else:
        print("[依赖] 未找到 S0_FJ.py，将自动尝试读取本地 Stage A 文件；若仍缺失则启用兜底共同初态。")

    z_pre, stubborn_mask, source_desc = load_common_initial_state()
    print(f"[共同初态来源] {source_desc}")
    print(f"[样本规模] N = {len(z_pre)}")
    print(f"[顽固者比例] {np.mean(stubborn_mask):.4f}")

    neighbors = watts_strogatz_neighbors(len(z_pre), WS_K, WS_P, seed=WS_SEED)
    deg_arr = degree_array(neighbors)
    print(f"[网络诊断] degree: min={deg_arr.min():.0f}, max={deg_arr.max():.0f}, mean={deg_arr.mean():.2f}, std={deg_arr.std():.4f}")

    # S0
    z0, step0, md0, w0 = fj_update_to_convergence(
        s_init=z_pre,
        neighbors=neighbors,
        stubborn_mask=stubborn_mask,
        self_weight_normal=SELF_WEIGHT_NORMAL,
        self_weight_stubborn=SELF_WEIGHT_STUBBORN,
        neighbor_weight=NEIGHBOR_WEIGHT,
        max_steps=MAX_STEPS,
        tol=TOL,
    )
    print(f"\n[S0] 收敛 step={step0}, max_delta={md0:.6e}")

    results = {"S0": z0}
    for name, lam in S2_LAMBDAS.items():
        z_s2, step, md, _ = fj_update_to_convergence_global_neutral_exposure(
            s_init=z_pre,
            neighbors=neighbors,
            stubborn_mask=stubborn_mask,
            lam=lam,
            neutral_value=NEUTRAL_VALUE,
            self_weight_normal=SELF_WEIGHT_NORMAL,
            self_weight_stubborn=SELF_WEIGHT_STUBBORN,
            neighbor_weight=NEIGHBOR_WEIGHT,
            max_steps=MAX_STEPS,
            tol=TOL,
        )
        results[name] = z_s2
        print(f"[{name}] λ={lam:.2f}, step={step}, max_delta={md:.6e}")

    # 控制台摘要
    for g in ["S0", "S2-low", "S2-mid", "S2-high"]:
        print_group_summary(g, compute_metrics_full(results[g], neighbors))

    # 图表输出
    plot_s2_distribution_compare(results, ROOT / "fig_5_7_s2_distribution_compare.png")
    figure_s5_files = plot_s2_composition_change(results, ROOT / "Figure_S5")
    figure_s6_files = plot_s2_mid_migration(
        z_pre, results["S2-mid"], ROOT / "Figure_S6"
    )
    plot_s2_lambda_metrics(results, ROOT / "fig_5_10_s2_lambda_metrics.png", neighbors)

    # 表5-2
    table = build_s2_metrics_table(results, neighbors)
    csv_path = ROOT / "table_5_2_s2_metrics.csv"
    xlsx_path = ROOT / "table_5_2_s2_metrics.xlsx"

    if pd is not None and hasattr(table, "to_csv"):
        table.to_csv(csv_path, index=False, encoding="utf-8-sig")
        try:
            table.to_excel(xlsx_path, index=False)
            print(f"\n[输出] 已保存：{xlsx_path.name}")
        except Exception:
            pass
    else:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
            writer.writeheader()
            writer.writerows(table)

    print(f"[输出] 已保存：fig_5_7_s2_distribution_compare.png")
    for figure_s5_file in figure_s5_files:
        print(f"[输出] 已保存：{figure_s5_file.name}")
    for figure_s6_file in figure_s6_files:
        print(f"[输出] 已保存：{figure_s6_file.name}")
    print(f"[输出] 已保存：fig_5_10_s2_lambda_metrics.png")
    print(f"[输出] 已保存：table_5_2_s2_metrics.csv")
    print("\n完成：当前脚本仅保留 S2 全局中立暴露执行路径。")


if __name__ == "__main__":
    main()
# ===== PATCH END =====
