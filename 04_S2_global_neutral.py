# -*- coding: utf-8 -*-
"""
S2 全局中立暴露：生成不同暴露强度下的意见密度曲线图
========================================================
输出图：
- fig_4_5_s2_density_curves.png
- fig_4_5_s2_density_curves.svg

说明：
1. 使用完整仿真结果中的节点意见值绘制 KDE 密度曲线；
2. 中文字体优先使用宋体，英文与数字优先使用 Times New Roman；
3. 图例使用中文全称；
4. 若本地缺失 S0_FJ.py，则沿用原脚本的本地 Stage A 文件读取或兜底生成机制。
"""

from __future__ import annotations
import os
import sys
import csv
import importlib.util
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

try:
    import pandas as pd
except Exception:
    pd = None


# =============================
# 0. 路径设置
# =============================
try:
    ROOT = Path(__file__).resolve().parent
except NameError:
    ROOT = Path.cwd()


# =============================
# 1. 字体设置：中文宋体，英文 Times New Roman
# =============================
def get_font(preferred_names, fallback="DejaVu Sans"):
    available_fonts = {f.name for f in fm.fontManager.ttflist}
    for name in preferred_names:
        if name in available_fonts:
            return name
    return fallback


CH_FONT_NAME = get_font(["SimSun", "宋体", "Songti SC", "STSong"], fallback="Microsoft YaHei")
EN_FONT_NAME = get_font(["Times New Roman", "Times"], fallback="DejaVu Serif")

plt.rcParams["font.family"] = [EN_FONT_NAME, CH_FONT_NAME]
plt.rcParams["font.serif"] = [EN_FONT_NAME]
plt.rcParams["font.sans-serif"] = [CH_FONT_NAME]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

CH_FONT = fm.FontProperties(family=CH_FONT_NAME, size=11)
CH_FONT_TITLE = fm.FontProperties(family=CH_FONT_NAME, size=14, weight="bold")
CH_FONT_LEGEND = fm.FontProperties(family=CH_FONT_NAME, size=10)
EN_FONT = fm.FontProperties(family=EN_FONT_NAME, size=11)
EN_FONT_TICK = fm.FontProperties(family=EN_FONT_NAME, size=10)


# =============================
# 2. 统一配置
# =============================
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

S2_LAMBDAS = {
    "S2-low": 0.05,
    "S2-mid": 0.10,
    "S2-high": 0.15,
}


# =============================
# 3. 加载 S0_FJ.py
# =============================
def _load_module_from_candidates(candidates):
    for name in candidates:
        f = ROOT / name
        if f.exists() and f.is_file():
            spec = importlib.util.spec_from_file_location(f.stem, str(f))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod, f.name
    return None, None


_S0_MOD, _S0_FILE = _load_module_from_candidates([
    "S0_FJ.py",
    "s0_fj.py",
    "S0-FJ.py",
    "S0 FJ.py",
])


# =============================
# 4. 网络函数
# =============================
def watts_strogatz_neighbors(n: int, k: int, p: float, seed: int = 123):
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

    for i in range(n):
        for d in range(1, half + 1):
            j = (i + d) % n
            neighbors[i].add(j)
            neighbors[j].add(i)

    for i in range(n):
        for d in range(1, half + 1):
            j = (i + d) % n
            if i < j and rng.random() < p:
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


# =============================
# 5. 共同初态加载
# =============================
def _search_stage_a_files():
    candidates = [
        ROOT / "stage_a_output.npz",
        ROOT / "z_pre.npy",
        ROOT / "z_pre.npz",
        ROOT / "stage_a.npz",
    ]
    return [p for p in candidates if p.exists()]


def _fallback_generate_stage_a(n: int = N_FALLBACK, seed: int = 2025):
    rng = np.random.default_rng(seed)

    n_left = n // 2
    n_right = n - n_left

    left = rng.beta(2.2, 8.5, size=n_left)
    right = rng.beta(8.5, 2.2, size=n_right)
    z_pre = np.concatenate([left, right])
    rng.shuffle(z_pre)

    stubborn_mask = np.zeros(n, dtype=bool)
    stubborn_idx = rng.choice(np.arange(n), size=max(1, int(0.10 * n)), replace=False)
    stubborn_mask[stubborn_idx] = True

    return z_pre.astype(float), stubborn_mask


def load_common_initial_state():
    if _S0_MOD is not None and hasattr(_S0_MOD, "enhanced_polarization_model"):
        out = _S0_MOD.enhanced_polarization_model()
        z_pre = np.asarray(out[1], dtype=float)
        stubborn_mask = np.asarray(out[7], dtype=bool)
        return z_pre, stubborn_mask, f"复用 {_S0_FILE}: enhanced_polarization_model()"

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

    z_pre, stubborn_mask = _fallback_generate_stage_a()
    return z_pre, stubborn_mask, "未找到 S0_FJ / Stage A 文件，已启用兜底双峰共同初态"


# =============================
# 6. 指标函数
# =============================
def compute_metrics(x: np.ndarray):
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
        raise ValueError(f"三区间占比之和不为 1，当前为 {total:.10f}，请检查阈值定义。")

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

    name_map = {
        "S0": "无干预对照组",
        "S2-low": "全局中立暴露-低暴露组",
        "S2-mid": "全局中立暴露-中暴露组",
        "S2-high": "全局中立暴露-高暴露组",
    }

    for name in order:
        x = np.asarray(results[name], dtype=float)
        m = compute_metrics_full(x, neighbors)
        rows.append({
            "Group": name,
            "Group_CN": name_map[name],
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


# =============================
# 7. FJ 更新
# =============================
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
    w_self = np.where(
        stubborn_mask,
        float(self_weight_stubborn),
        float(self_weight_normal)
    ).astype(float)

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
                z_new[i] = (
                    w_self[i] * s_init[i]
                    + float(neighbor_weight) * float(np.sum(z[neigh_list[i]]))
                ) / denom[i]

        max_delta = float(np.max(np.abs(z_new - z)))
        z = z_new

        if max_delta < float(tol):
            return z, step, max_delta, w_self

    return z, int(max_steps), max_delta, w_self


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
    s_init = np.asarray(s_init, dtype=float)
    stubborn_mask = np.asarray(stubborn_mask, dtype=bool)

    n = len(s_init)
    w_self = np.where(
        stubborn_mask,
        float(self_weight_stubborn),
        float(self_weight_normal)
    ).astype(float)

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
                fj_part[i] = (
                    w_self[i] * s_init[i]
                    + float(neighbor_weight) * float(np.sum(z[neigh_list[i]]))
                ) / denom[i]

        z_new = (1.0 - lam) * fj_part + lam * float(neutral_value)

        max_delta = float(np.max(np.abs(z_new - z)))
        z = z_new

        if max_delta < float(tol):
            return z, step, max_delta, w_self

    return z, int(max_steps), max_delta, w_self


# =============================
# 8. 密度曲线图
# =============================
def manual_gaussian_kde(sample: np.ndarray, grid: np.ndarray, bandwidth: float = 0.045):
    """
    使用 NumPy 手写 Gaussian KDE，避免依赖 scipy。
    bandwidth 可根据图形平滑程度微调，常用范围为 0.035—0.060。
    """
    sample = np.asarray(sample, dtype=float)
    sample = np.clip(sample, 0.0, 1.0)

    grid = np.asarray(grid, dtype=float)
    bw = float(bandwidth)

    if bw <= 0:
        raise ValueError("bandwidth 必须为正数。")

    diff = (grid[None, :] - sample[:, None]) / bw
    density = np.exp(-0.5 * diff ** 2).sum(axis=0)
    density = density / (len(sample) * bw * np.sqrt(2.0 * np.pi))

    return density


def plot_s2_density_curves(
    results: dict,
    out_png: Path,
    out_svg: Path | None = None,
    bandwidth: float = 0.045,
):
    order = ["S0", "S2-low", "S2-mid", "S2-high"]

    label_map = {
        "S0": "无干预对照组",
        "S2-low": "全局中立暴露-低暴露组",
        "S2-mid": "全局中立暴露-中暴露组",
        "S2-high": "全局中立暴露-高暴露组",
    }

    color_map = {
        "S0": "#2F6FAE",
        "S2-low": "#E79A3F",
        "S2-mid": "#4C9A52",
        "S2-high": "#C94C4C",
    }

    x_grid = np.linspace(0.0, 1.0, 500)

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for name in order:
        y = manual_gaussian_kde(
            sample=np.asarray(results[name], dtype=float),
            grid=x_grid,
            bandwidth=bandwidth,
        )

        ax.plot(
            x_grid,
            y,
            linewidth=2.0,
            color=color_map[name],
            label=label_map[name],
        )

    ax.axvline(
        0.5,
        color="0.45",
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
        zorder=1
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)

    ax.set_xlabel("Opinion", fontproperties=EN_FONT, labelpad=8)
    ax.set_ylabel("Density", fontproperties=EN_FONT, labelpad=8)

    ax.set_title(
        "全局中立暴露不同暴露强度下意见密度变化图",
        fontproperties=CH_FONT_TITLE,
        pad=14
    )

    ax.grid(True, axis="both", linestyle="-", linewidth=0.45, alpha=0.16)

    for tick in ax.get_xticklabels():
        tick.set_fontproperties(EN_FONT_TICK)
    for tick in ax.get_yticklabels():
        tick.set_fontproperties(EN_FONT_TICK)

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_alpha(0.85)

    ax.legend(
        loc="upper right",
        prop=CH_FONT_LEGEND,
        frameon=True,
        framealpha=0.95,
        edgecolor="0.75"
    )

    fig.tight_layout()
    fig.savefig(out_png, dpi=600, bbox_inches="tight", facecolor="white")

    if out_svg is not None:
        fig.savefig(out_svg, bbox_inches="tight", facecolor="white")

    plt.close(fig)


# =============================
# 9. 主程序
# =============================
def main():
    print("\n===== S2 全局中立暴露：密度曲线图输出版 =====")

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

    print(
        f"[网络诊断] degree: "
        f"min={deg_arr.min():.0f}, "
        f"max={deg_arr.max():.0f}, "
        f"mean={deg_arr.mean():.2f}, "
        f"std={deg_arr.std():.4f}"
    )

    z0, step0, md0, _ = fj_update_to_convergence(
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

    for g in ["S0", "S2-low", "S2-mid", "S2-high"]:
        print_group_summary(g, compute_metrics_full(results[g], neighbors))

    plot_s2_density_curves(
        results=results,
        out_png=ROOT / "fig_4_5_s2_density_curves.png",
        out_svg=ROOT / "fig_4_5_s2_density_curves.svg",
        bandwidth=0.045,
    )

    table = build_s2_metrics_table(results, neighbors)
    csv_path = ROOT / "table_4_4_s2_metrics.csv"
    xlsx_path = ROOT / "table_4_4_s2_metrics.xlsx"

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

    print(f"[输出] 已保存：fig_4_5_s2_density_curves.png")
    print(f"[输出] 已保存：fig_4_5_s2_density_curves.svg")
    print(f"[输出] 已保存：table_4_4_s2_metrics.csv")
    print("\n完成：已生成全局中立暴露不同暴露强度下的意见密度曲线图。")


if __name__ == "__main__":
    main()