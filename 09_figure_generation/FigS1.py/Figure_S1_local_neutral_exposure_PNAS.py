# -*- coding: utf-8 -*-
"""Generate the PNAS-ready SI Figure S1 for local neutral exposure.

The figure compares the terminal opinion-density distributions of the
no-intervention control (S0) and the low, medium, and high local-neutral-
exposure conditions.  All text inside the figure is English.  The figure
number and caption are intentionally omitted because they belong in the SI
LaTeX caption, not inside the artwork.

Outputs (written beside this script):
    Figure_S1_local_neutral_exposure_density.png  (600 dpi)
    Figure_S1_local_neutral_exposure_density.pdf  (vector)
    Figure_S1_local_neutral_exposure_density.svg  (vector)
    Figure_S1_local_neutral_exposure_metrics.csv
"""

from __future__ import annotations

import csv
import importlib.util
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_STEM = "Figure_S1_local_neutral_exposure_density"

# These values reproduce the three exposure levels used by the supplied
# local-neutral-exposure scripts.  Change only this mapping if the experiment
# definition is revised.
S1_BUDGETS = {
    "S1-low": 20,
    "S1-mid": 40,
    "S1-high": 60,
}

NEUTRAL_VALUE = 0.5
WS_K = 10
WS_P = 0.1
WS_SEED = 123
SELECTION_SEED = 2025
SELF_WEIGHT_NORMAL = 150.0
SELF_WEIGHT_STUBBORN = 300.0
NEIGHBOR_WEIGHT = 0.5
MAX_STEPS = 100
TOL = 1e-6
KDE_BANDWIDTH = 0.045


def load_s0_module():
    """Load the supplied S0_FJ.py without requiring it beside this script."""
    candidates = []
    env_path = os.environ.get("S0_FJ_PATH")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            Path(__file__).resolve().with_name("S0_FJ.py"),
            Path(r"C:\Users\柏秀佩\PycharmProjects\画图\S0_FJ.py"),
        ]
    )

    for candidate in candidates:
        if not candidate.is_file():
            continue
        spec = importlib.util.spec_from_file_location("s0_fj_source", candidate)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        required = (
            "enhanced_polarization_model",
            "watts_strogatz_neighbors",
            "fj_update_to_convergence",
        )
        if all(hasattr(module, name) for name in required):
            return module, candidate

    checked = "\n".join(f"  - {p}" for p in candidates)
    raise FileNotFoundError(
        "S0_FJ.py was not found. Set S0_FJ_PATH or place it beside this "
        f"script. Checked:\n{checked}"
    )


def degree_array(neighbors) -> np.ndarray:
    return np.asarray([len(neighbors[i]) for i in range(len(neighbors))], dtype=float)


def local_camp_mask(z_pre: np.ndarray, band=(0.4, 0.6), side="auto") -> np.ndarray:
    """Replicate the camp-selection rule in the supplied S1 scripts."""
    left = z_pre < band[0]
    right = z_pre > band[1]
    if side == "left":
        return left
    if side == "right":
        return right
    if left.sum() != right.sum():
        return left if left.sum() > right.sum() else right
    left_extremity = np.mean(np.abs(z_pre[left] - 0.5)) if left.any() else 0.0
    right_extremity = np.mean(np.abs(z_pre[right] - 0.5)) if right.any() else 0.0
    return left if left_extremity >= right_extremity else right


def select_targets(
    z_pre: np.ndarray,
    neighbors,
    stubborn_mask: np.ndarray,
    k: int,
    *,
    candidate_mask: np.ndarray,
    seed: int = SELECTION_SEED,
) -> np.ndarray:
    """Select the highest-degree eligible nodes, with deterministic tie breaks."""
    rng = np.random.default_rng(seed)
    degrees = degree_array(neighbors)
    candidates = np.flatnonzero(candidate_mask & ~stubborn_mask)
    if k <= 0 or candidates.size == 0:
        return np.asarray([], dtype=int)
    if candidates.size <= k:
        return candidates.copy()
    shuffled = candidates[rng.permutation(candidates.size)]
    order = np.argsort(-degrees[shuffled], kind="mergesort")
    return shuffled[order[:k]]


def run_local_neutral_exposure(
    z_pre: np.ndarray,
    neighbors,
    stubborn_mask: np.ndarray,
    fixed_mask: np.ndarray,
):
    """Run the expressed-neutral FJ update used in the supplied S1 scripts."""
    z_pre = np.asarray(z_pre, dtype=float)
    stubborn_mask = np.asarray(stubborn_mask, dtype=bool)
    fixed_mask = np.asarray(fixed_mask, dtype=bool)
    n = len(z_pre)

    self_weights = np.where(
        stubborn_mask, SELF_WEIGHT_STUBBORN, SELF_WEIGHT_NORMAL
    ).astype(float)
    neighbor_arrays = [np.asarray(list(neighbors[i]), dtype=int) for i in range(n)]
    degrees = np.asarray([len(items) for items in neighbor_arrays], dtype=float)
    denominator = self_weights + degrees * NEIGHBOR_WEIGHT

    z = z_pre.copy()
    max_delta = np.inf
    for step in range(1, MAX_STEPS + 1):
        effective_z = z.copy()
        effective_z[fixed_mask] = NEUTRAL_VALUE
        z_new = np.empty_like(z)

        for i in range(n):
            if fixed_mask[i]:
                z_new[i] = NEUTRAL_VALUE
            elif degrees[i] == 0:
                z_new[i] = z_pre[i]
            else:
                z_new[i] = (
                    self_weights[i] * z_pre[i]
                    + NEIGHBOR_WEIGHT * float(np.sum(effective_z[neighbor_arrays[i]]))
                ) / denominator[i]

        max_delta = float(np.max(np.abs(z_new - z)))
        z = z_new
        if max_delta < TOL:
            return z, step, max_delta

    return z, MAX_STEPS, max_delta


def manual_gaussian_kde(
    sample: np.ndarray, grid: np.ndarray, bandwidth: float = KDE_BANDWIDTH
) -> np.ndarray:
    """Gaussian KDE matching the supplied global-neutral-exposure reference."""
    sample = np.clip(np.asarray(sample, dtype=float), 0.0, 1.0)
    grid = np.asarray(grid, dtype=float)
    if bandwidth <= 0:
        raise ValueError("KDE bandwidth must be positive.")
    standardized = (grid[None, :] - sample[:, None]) / float(bandwidth)
    density = np.exp(-0.5 * standardized**2).sum(axis=0)
    return density / (len(sample) * bandwidth * np.sqrt(2.0 * np.pi))


def configure_figure_style() -> None:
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


def plot_density_comparison(results: dict[str, np.ndarray]) -> list[Path]:
    configure_figure_style()
    order = ["S0", "S1-low", "S1-mid", "S1-high"]
    colors = {
        "S0": "#1F77B4",
        "S1-low": "#FF7F0E",
        "S1-mid": "#2CA02C",
        "S1-high": "#D62728",
    }
    line_styles = {"S0": "-", "S1-low": "--", "S1-mid": "-.", "S1-high": ":"}
    x_grid = np.linspace(0.0, 1.0, 600)

    fig, ax = plt.subplots(figsize=(7.1, 4.45), dpi=150)
    for name in order:
        ax.plot(
            x_grid,
            manual_gaussian_kde(results[name], x_grid),
            color=colors[name],
            linestyle=line_styles[name],
            linewidth=1.8,
            label=name,
        )

    ax.axvline(
        NEUTRAL_VALUE,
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

    paths = [
        OUTPUT_DIR / f"{OUTPUT_STEM}.png",
        OUTPUT_DIR / f"{OUTPUT_STEM}.pdf",
        OUTPUT_DIR / f"{OUTPUT_STEM}.svg",
    ]
    fig.savefig(paths[0], dpi=600, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], bbox_inches="tight")
    plt.close(fig)
    return paths


def summarize(opinions: np.ndarray) -> dict[str, float]:
    x = np.clip(np.asarray(opinions, dtype=float), 0.0, 1.0)
    extreme = ((x < 0.2) | (x > 0.8)).mean()
    strong = (((x >= 0.2) & (x < 0.4)) | ((x > 0.6) & (x <= 0.8))).mean()
    moderate = ((x >= 0.4) & (x <= 0.6)).mean()
    return {
        "Variance": float(np.var(x)),
        "MAD": float(np.mean(np.abs(x - 0.5))),
        "Extreme_share": float(extreme),
        "Strong_share": float(strong),
        "ModerateNeutral_share": float(moderate),
    }


def save_metrics(results: dict[str, np.ndarray]) -> Path:
    path = OUTPUT_DIR / "Figure_S1_local_neutral_exposure_metrics.csv"
    fieldnames = [
        "Group",
        "Variance",
        "MAD",
        "Extreme_share",
        "Strong_share",
        "ModerateNeutral_share",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for group in ["S0", "S1-low", "S1-mid", "S1-high"]:
            writer.writerow({"Group": group, **summarize(results[group])})
    return path


def main() -> None:
    s0_module, s0_path = load_s0_module()
    print(f"[Source model] {s0_path}")

    stage_a = s0_module.enhanced_polarization_model()
    z_pre = np.asarray(stage_a[1], dtype=float)
    stubborn_mask = np.asarray(stage_a[7], dtype=bool)
    neighbors = s0_module.watts_strogatz_neighbors(len(z_pre), WS_K, WS_P, seed=WS_SEED)

    z0, s0_step, s0_delta, _ = s0_module.fj_update_to_convergence(
        s_init=z_pre,
        neighbors=neighbors,
        stubborn_mask=stubborn_mask,
        self_weight_normal=SELF_WEIGHT_NORMAL,
        self_weight_stubborn=SELF_WEIGHT_STUBBORN,
        neighbor_weight=NEIGHBOR_WEIGHT,
        max_steps=MAX_STEPS,
        tol=TOL,
    )
    results: dict[str, np.ndarray] = {"S0": np.asarray(z0, dtype=float)}
    print(f"[S0] step={s0_step}, max_delta={s0_delta:.3e}")

    camp = local_camp_mask(z_pre, band=(0.4, 0.6), side="auto")
    for group, budget in S1_BUDGETS.items():
        targets = select_targets(
            z_pre,
            neighbors,
            stubborn_mask,
            budget,
            candidate_mask=camp,
        )
        fixed_mask = np.zeros(len(z_pre), dtype=bool)
        fixed_mask[targets] = True
        opinions, step, max_delta = run_local_neutral_exposure(
            z_pre, neighbors, stubborn_mask, fixed_mask
        )
        results[group] = opinions
        print(
            f"[{group}] selected={len(targets)}, step={step}, "
            f"max_delta={max_delta:.3e}"
        )

    image_paths = plot_density_comparison(results)
    metrics_path = save_metrics(results)
    for path in [*image_paths, metrics_path]:
        print(f"[Saved] {path}")


if __name__ == "__main__":
    main()
