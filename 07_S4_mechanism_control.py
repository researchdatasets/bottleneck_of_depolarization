# -*- coding: utf-8 -*-
"""S4 最小机制控制实验。

代码模型的唯一依据是相邻 06 目录中的
``s4_exposure_with_figures_color.py``。本文件不修改 06，也不从论文或 SI
重新设计模型。F0、WS 网络、S0/FJ、候选集、指标和 S4-mid 基准运行均直接
调用 06 的原函数；机制重放严格保留 06 的更新顺序与公式。

实验组：
    Control          = 06 中的 S0
    TSO-mid control  = 完整外部触达，但 update_reference=False
    TSO-mid complete = 06 原始 S4-mid，update_reference=True

两个 S4 组共同重放由 06 原始 S4-mid 实际运行捕获的完整 event_plan，包括：
每轮触达节点、reach 随机数、每次触达的权威样本 ID，以及每轮每个节点的
p_mix 随机样本 ID。两组唯一的实验开关是 update_reference。
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE_FILE = (
    HERE.parent
    / "06_S4_targeted_outreach.py"
    / "s4_exposure_with_figures_color.py"
)
OUTPUT_DIR = HERE / "s4_mechanism_control_outputs"
TABLE_PATH = OUTPUT_DIR / "table2_mechanism_control.csv"
EVENT_PLAN_PATH = OUTPUT_DIR / "s4_mid_event_plan.json"
ROUND_TRACE_PATH = OUTPUT_DIR / "s4_mid_mechanism_round_trace.csv"
VALIDATION_PATH = OUTPUT_DIR / "s4_mid_mechanism_validation.txt"
FIGURE_PATH = OUTPUT_DIR / "fig_s4_mid_mechanism_comparison.png"
METHOD_REPORT_PATH = OUTPUT_DIR / "s4_method_consistency_report.txt"


# 06 原始 S4-mid 参数：逐项显式列出，便于审计；数值不作改动。
S4_MID_PARAMS = {
    "self_weight_normal": 150.0,
    "self_weight_stubborn": 300.0,
    "neighbor_weight": 0.5,
    "authority_value": 0.5,
    "lambda_mix": 0.22,
    "sample_k": 35,
    "D_max": 0.12,
    "D_warmup_steps": 60,
    "R_max": 0.85,
    "reach_p_max": 0.020,
    "reach_warmup_steps": 60,
    "p_mix_max": 0.006,
    "p_mix_warmup_steps": 80,
    "nudge_fraction": 0.60,
    "nudge_selection": "top_score",
    "per_agent_unique_sample": True,
    "opposite_frac": 0.50,
    "openness_boost": 0.25,
    "w_self_floor_ratio": 0.50,
    "opinion_boost": 0.75,
    "max_move_fraction": 0.20,
    "max_steps": 220,
    "master_seed": 20250101,
}


def load_source_module():
    """加载 06 源文件；不复制或修改其中的模型函数。"""
    if not SOURCE_FILE.is_file():
        raise FileNotFoundError(f"找不到 06 源文件：{SOURCE_FILE}")
    spec = importlib.util.spec_from_file_location("s4_source_06", SOURCE_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 06 源文件：{SOURCE_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SOURCE = load_source_module()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _plain_value(value):
    """把 NumPy 随机结果转为可保存的 Python 标量或列表。"""
    arr = np.asarray(value)
    if arr.ndim == 0:
        return arr.item()
    return arr.tolist()


class RecordingRandomState:
    """代理 06 的 RandomState，只记录结果，不改变随机算法或调用顺序。"""

    def __init__(self, seed, real_random_state, event_sink):
        self._rng = real_random_state(seed)
        self._event_sink = event_sink

    def rand(self, *size):
        value = self._rng.rand(*size)
        self._event_sink.append(("rand", _plain_value(value)))
        return value

    def choice(self, a, size=None, replace=True, p=None):
        value = self._rng.choice(a, size=size, replace=replace, p=p)
        pool_size = int(a) if np.isscalar(a) else int(len(a))
        if size is None:
            requested_size = None
        elif np.isscalar(size):
            requested_size = int(size)
        else:
            requested_size = [int(v) for v in size]
        self._event_sink.append(
            (
                "choice",
                pool_size,
                requested_size,
                _plain_value(value),
            )
        )
        return value


def run_original_s4_mid_and_record_rng(
    z_pre,
    neighbors,
    stubborn_mask,
    fixed_candidate_mask,
):
    """调用 06 的原 S4 函数，并旁路记录全部随机结果。"""
    recorded_rng_events = []
    real_random_state = SOURCE.np.random.RandomState

    def recording_factory(seed):
        return RecordingRandomState(
            seed, real_random_state, recorded_rng_events
        )

    # SOURCE.np 就是 NumPy 模块；仅在本次函数调用期间临时代理，finally 恢复。
    SOURCE.np.random.RandomState = recording_factory
    try:
        result = SOURCE.fj_update_authority_rdn_ar_nudge_fixed220(
            s_init=z_pre,
            neighbors=neighbors,
            stubborn_mask=stubborn_mask,
            self_weight_normal=S4_MID_PARAMS["self_weight_normal"],
            self_weight_stubborn=S4_MID_PARAMS["self_weight_stubborn"],
            neighbor_weight=S4_MID_PARAMS["neighbor_weight"],
            authority_value=S4_MID_PARAMS["authority_value"],
            lambda_mix=S4_MID_PARAMS["lambda_mix"],
            sample_k=S4_MID_PARAMS["sample_k"],
            D_max=S4_MID_PARAMS["D_max"],
            D_warmup_steps=S4_MID_PARAMS["D_warmup_steps"],
            R_max=S4_MID_PARAMS["R_max"],
            reach_p_max=S4_MID_PARAMS["reach_p_max"],
            reach_warmup_steps=S4_MID_PARAMS["reach_warmup_steps"],
            p_mix_max=S4_MID_PARAMS["p_mix_max"],
            p_mix_warmup_steps=S4_MID_PARAMS["p_mix_warmup_steps"],
            nudge_fraction=S4_MID_PARAMS["nudge_fraction"],
            nudge_selection=S4_MID_PARAMS["nudge_selection"],
            per_agent_unique_sample=S4_MID_PARAMS[
                "per_agent_unique_sample"
            ],
            opposite_frac=S4_MID_PARAMS["opposite_frac"],
            openness_boost=S4_MID_PARAMS["openness_boost"],
            w_self_floor_ratio=S4_MID_PARAMS["w_self_floor_ratio"],
            opinion_boost=S4_MID_PARAMS["opinion_boost"],
            max_move_fraction=S4_MID_PARAMS["max_move_fraction"],
            max_steps=S4_MID_PARAMS["max_steps"],
            master_seed=S4_MID_PARAMS["master_seed"],
            group_label="S4-mid-original-06",
            fixed_candidate_mask=fixed_candidate_mask,
            shared_candidate_set_flag=True,
            return_trace=False,
            trace_output_dir=None,
            debug_print_every=0,
        )
    finally:
        SOURCE.np.random.RandomState = real_random_state

    return result, recorded_rng_events


def _consume(events, cursor, expected_kind):
    if cursor >= len(events):
        raise AssertionError("随机事件记录提前耗尽。")
    event = events[cursor]
    if event[0] != expected_kind:
        raise AssertionError(
            f"随机事件 {cursor} 应为 {expected_kind}，实际为 {event[0]}。"
        )
    return event, cursor + 1


def build_event_plan_from_recorded_rng(
    recorded_rng_events,
    neighbors,
    fixed_candidate_mask,
    original_result,
):
    """按 06 的循环结构把平铺随机结果解析为逐轮统一 event_plan。"""
    candidate_mask = np.asarray(fixed_candidate_mask, dtype=bool)
    candidate_ids = np.where(candidate_mask)[0]
    candidate_set = {int(v) for v in candidate_ids.tolist()}
    N = len(neighbors)
    max_steps = int(S4_MID_PARAMS["max_steps"])
    expected_first_authority_size = int(
        round(
            S4_MID_PARAMS["sample_k"]
            * S4_MID_PARAMS["opposite_frac"]
        )
    )
    expected_second_authority_size = (
        int(S4_MID_PARAMS["sample_k"])
        - expected_first_authority_size
    )

    cursor = 0
    rounds = []
    parsed_outreach_events = 0

    for round_number in range(1, max_steps + 1):
        reach_draws = []  # 与 metadata.candidate_ids 同序
        touched_ids = []
        authority_sample_ids = {}
        p_mix_sample_ids = [None] * N  # 下标即 node_id

        for i in range(N):
            if i in candidate_set:
                reach_event, cursor = _consume(
                    recorded_rng_events, cursor, "rand"
                )
                reach_draws.append(float(reach_event[1]))

                # 成功触达时，06 紧接着从对立池抽18个、全体抽17个；
                # 未触达时，下一个 choice 直接是 pool_size=N 的 p_mix 抽样。
                next_event = recorded_rng_events[cursor]
                touched = (
                    next_event[0] == "choice"
                    and int(next_event[1]) < N
                )
                if touched:
                    first, cursor = _consume(
                        recorded_rng_events, cursor, "choice"
                    )
                    second, cursor = _consume(
                        recorded_rng_events, cursor, "choice"
                    )
                    if int(first[2]) != expected_first_authority_size:
                        raise AssertionError("权威样本第一部分规模与 06 不一致。")
                    if int(second[1]) != N:
                        raise AssertionError("权威样本第二部分并非从全体抽取。")
                    if int(second[2]) != expected_second_authority_size:
                        raise AssertionError("权威样本第二部分规模与 06 不一致。")

                    sample_ids = [int(v) for v in first[3]] + [
                        int(v) for v in second[3]
                    ]
                    if len(sample_ids) != int(S4_MID_PARAMS["sample_k"]):
                        raise AssertionError("权威样本总规模与 sample_k 不一致。")
                    touched_ids.append(int(i))
                    authority_sample_ids[str(i)] = sample_ids
                    parsed_outreach_events += 1

            di = len(neighbors[i])
            if di > 0:
                mix_event, cursor = _consume(
                    recorded_rng_events, cursor, "choice"
                )
                if int(mix_event[1]) != N or int(mix_event[2]) != di:
                    raise AssertionError(
                        f"round={round_number}, node={i} 的 p_mix 抽样不匹配。"
                    )
                p_mix_sample_ids[i] = [int(v) for v in mix_event[3]]

        if len(reach_draws) != len(candidate_ids):
            raise AssertionError("每轮 reach 随机数数量与候选集规模不一致。")

        rounds.append(
            {
                "round": round_number,
                "D_t": SOURCE.schedule_linear(
                    round_number,
                    S4_MID_PARAMS["D_warmup_steps"],
                    S4_MID_PARAMS["D_max"],
                ),
                "reach_p_t": SOURCE.schedule_linear(
                    round_number,
                    S4_MID_PARAMS["reach_warmup_steps"],
                    S4_MID_PARAMS["reach_p_max"],
                ),
                "p_mix_t": SOURCE.schedule_linear(
                    round_number,
                    S4_MID_PARAMS["p_mix_warmup_steps"],
                    S4_MID_PARAMS["p_mix_max"],
                ),
                "reach_draws": reach_draws,
                "touched_ids": touched_ids,
                "authority_sample_ids": authority_sample_ids,
                "p_mix_sample_ids": p_mix_sample_ids,
            }
        )

    if cursor != len(recorded_rng_events):
        raise AssertionError(
            f"仍有 {len(recorded_rng_events) - cursor} 个随机事件未解析。"
        )

    original_count = int(
        original_result["mechanism_summary"]["actual_touched_count"]
    )
    if parsed_outreach_events != original_count:
        raise AssertionError(
            "event_plan 解析出的触达次数与 06 原始结果不一致。"
        )

    return {
        "metadata": {
            "source_file": str(SOURCE_FILE),
            "source_sha256": sha256_file(SOURCE_FILE),
            "generator": (
                "06原始fj_update_authority_rdn_ar_nudge_fixed220的实际随机结果"
            ),
            "candidate_ids": [int(v) for v in candidate_ids.tolist()],
            "candidate_set_size": int(candidate_ids.size),
            "N": int(N),
            "max_steps": max_steps,
            "parameters": dict(S4_MID_PARAMS),
            "outreach_events": parsed_outreach_events,
            "random_inputs_recorded": [
                "reach_draws",
                "touched_ids",
                "authority_sample_ids",
                "p_mix_sample_ids",
            ],
        },
        "rounds": rounds,
    }


def save_event_plan(event_plan):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with EVENT_PLAN_PATH.open("w", encoding="utf-8-sig") as f:
        json.dump(
            event_plan,
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )


def load_event_plan():
    with EVENT_PLAN_PATH.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def run_s4_mid_from_event_plan(
    s_init,
    neighbors,
    stubborn_mask,
    fixed_candidate_mask,
    event_plan,
    *,
    update_reference: bool,
):
    """按 06 的 S4 公式重放 event_plan；唯一开关是 update_reference。"""
    s0 = np.asarray(s_init, dtype=float)
    N = len(s0)
    s_dyn = s0.copy()
    initial_reference = s0.copy()
    z = s0.copy()

    self_weight_normal = S4_MID_PARAMS["self_weight_normal"]
    self_weight_stubborn = S4_MID_PARAMS["self_weight_stubborn"]
    neighbor_weight = S4_MID_PARAMS["neighbor_weight"]
    w_self = np.where(
        stubborn_mask, self_weight_stubborn, self_weight_normal
    ).astype(float)
    deg = np.array([len(neighbors[i]) for i in range(N)], dtype=float)
    susceptibility = (deg * neighbor_weight) / (
        w_self + deg * neighbor_weight + 1e-12
    )

    candidate_mask = np.asarray(fixed_candidate_mask, dtype=bool).copy()
    candidate_mask &= ~np.asarray(stubborn_mask, dtype=bool)
    candidate_ids = np.where(candidate_mask)[0]
    planned_candidate_ids = np.asarray(
        event_plan["metadata"]["candidate_ids"], dtype=int
    )
    if not np.array_equal(candidate_ids, planned_candidate_ids):
        raise AssertionError("重放时 candidate_ids 与 event_plan 不一致。")

    candidate_set_size = int(candidate_ids.size)
    touched_candidate_ids = set()
    cumulative_outreach_events = 0
    touched_ids_by_round = []
    round_metrics = []

    rounds = event_plan["rounds"]
    if len(rounds) != int(S4_MID_PARAMS["max_steps"]):
        raise AssertionError("event_plan 轮数不等于 06 的 max_steps。")

    for step, planned_round in enumerate(rounds, start=1):
        if int(planned_round["round"]) != step:
            raise AssertionError("event_plan 的轮次顺序不连续。")

        z_new = z.copy()
        D_t = SOURCE.schedule_linear(
            step,
            S4_MID_PARAMS["D_warmup_steps"],
            S4_MID_PARAMS["D_max"],
        )
        reach_p_t = SOURCE.schedule_linear(
            step,
            S4_MID_PARAMS["reach_warmup_steps"],
            S4_MID_PARAMS["reach_p_max"],
        )
        p_mix_t = SOURCE.schedule_linear(
            step,
            S4_MID_PARAMS["p_mix_warmup_steps"],
            S4_MID_PARAMS["p_mix_max"],
        )

        # 三个 schedule 字段虽是确定量，也核对 event_plan 未被改写。
        if not np.isclose(D_t, float(planned_round["D_t"]), atol=0, rtol=0):
            raise AssertionError("event_plan 的 D_t 与 06 不一致。")
        if not np.isclose(
            reach_p_t,
            float(planned_round["reach_p_t"]),
            atol=0,
            rtol=0,
        ):
            raise AssertionError("event_plan 的 reach_p_t 与 06 不一致。")
        if not np.isclose(
            p_mix_t,
            float(planned_round["p_mix_t"]),
            atol=0,
            rtol=0,
        ):
            raise AssertionError("event_plan 的 p_mix_t 与 06 不一致。")

        touched_ids = [int(v) for v in planned_round["touched_ids"]]
        touched_set = set(touched_ids)
        if len(touched_ids) != len(touched_set):
            raise AssertionError(f"第 {step} 轮 touched_ids 存在重复。")
        if not touched_set.issubset(set(candidate_ids.tolist())):
            raise AssertionError(f"第 {step} 轮触达了候选集之外节点。")
        touched_ids_by_round.append(touched_ids)

        authority_samples = planned_round["authority_sample_ids"]
        mix_samples = planned_round["p_mix_sample_ids"]
        if len(mix_samples) != N:
            raise AssertionError("p_mix_sample_ids 未覆盖全部节点。")

        # reach_draws 在重放中不重新决定触达，但必须完整存在以保留外生计划。
        if len(planned_round["reach_draws"]) != candidate_set_size:
            raise AssertionError("event_plan 的 reach_draws 数量不完整。")

        for i in range(N):
            neigh = neighbors[i]
            di = len(neigh)
            exposed = i in touched_set
            g_i_last = None
            move_frac_last = 0.0

            if candidate_mask[i]:
                zi = float(z[i])
                extremity = abs(zi - 0.5) / 0.5
                extremity = float(np.clip(extremity, 0.0, 1.0))

                R_i = (
                    float(S4_MID_PARAMS["R_max"])
                    * (0.35 + 0.65 * extremity)
                    * (0.70 + 0.30 * float(susceptibility[i]))
                )
                R_i = float(
                    np.clip(R_i, 0.0, float(S4_MID_PARAMS["R_max"]))
                )

                # 保留 06 的 p_i 计算。成功与否由 06 实际运行生成的计划重放。
                p_i = reach_p_t * (0.55 + 0.45 * extremity)
                p_i = float(np.clip(p_i, 0.0, 1.0))
                _ = p_i

                if exposed:
                    key = str(i)
                    if key not in authority_samples:
                        raise AssertionError(
                            f"第 {step} 轮节点 {i} 缺少权威样本。"
                        )
                    sample_idx = np.asarray(authority_samples[key], dtype=int)
                    if sample_idx.size != int(S4_MID_PARAMS["sample_k"]):
                        raise AssertionError("权威样本规模与 sample_k 不一致。")
                    sample_mean = float(np.mean(z[sample_idx]))

                    g_i = (
                        (1.0 - float(S4_MID_PARAMS["lambda_mix"]))
                        * float(S4_MID_PARAMS["authority_value"])
                        + float(S4_MID_PARAMS["lambda_mix"])
                        * sample_mean
                    )
                    g_i_last = g_i

                    move_frac = D_t * R_i
                    move_frac = float(
                        np.clip(
                            move_frac,
                            0.0,
                            float(S4_MID_PARAMS["max_move_fraction"]),
                        )
                    )
                    move_frac_last = move_frac

                    # 两个 S4 组唯一不同的实验代码。
                    if update_reference:
                        s_dyn[i] = np.clip(
                            s_dyn[i]
                            + move_frac * (g_i - s_dyn[i]),
                            0.0,
                            1.0,
                        )

            w_self_eff = w_self[i]
            if exposed and (not stubborn_mask[i]):
                w_self_eff = max(
                    w_self[i]
                    * (1.0 - float(S4_MID_PARAMS["openness_boost"])),
                    w_self[i]
                    * float(S4_MID_PARAMS["w_self_floor_ratio"]),
                )

            denom = w_self_eff
            neigh_sum = 0.0
            if di > 0:
                fixed_sum = float(np.sum(z[list(neigh)]))
                if p_mix_t > 0:
                    rnd_idx = np.asarray(mix_samples[i], dtype=int)
                    if rnd_idx.size != di:
                        raise AssertionError(
                            f"第 {step} 轮节点 {i} 的 p_mix 样本数错误。"
                        )
                    random_sum = float(np.sum(z[rnd_idx]))
                    mixed_sum = (
                        (1.0 - p_mix_t) * fixed_sum
                        + p_mix_t * random_sum
                    )
                else:
                    mixed_sum = fixed_sum

                neigh_sum = neighbor_weight * mixed_sum
                denom += neighbor_weight * di

            if denom <= 1e-12:
                z_new[i] = s_dyn[i]
            else:
                z_new[i] = (
                    w_self_eff * s_dyn[i] + neigh_sum
                ) / denom

            # touch-only 仍执行 06 的外部中立信息输入与表达意见推动。
            if exposed and (g_i_last is not None):
                z_new[i] = np.clip(
                    z_new[i]
                    + float(S4_MID_PARAMS["opinion_boost"])
                    * float(move_frac_last)
                    * (float(g_i_last) - float(z_new[i])),
                    0.0,
                    1.0,
                )

        z = np.clip(z_new, 0.0, 1.0)
        cumulative_outreach_events += len(touched_ids)
        touched_candidate_ids.update(touched_ids)
        coverage = (
            len(touched_candidate_ids) / candidate_set_size
            if candidate_set_size > 0
            else 0.0
        )
        mean_reference_shift = (
            float(
                np.mean(
                    np.abs(
                        s_dyn[candidate_ids]
                        - initial_reference[candidate_ids]
                    )
                )
            )
            if candidate_set_size > 0
            else 0.0
        )
        metrics = SOURCE.compute_metrics_consistent(z)
        round_metrics.append(
            {
                "round": step,
                "touched_ids": touched_ids,
                "cumulative_outreach_events": cumulative_outreach_events,
                "coverage": float(coverage),
                "mean_reference_shift": mean_reference_shift,
                "variance": float(metrics["variance"]),
                "extreme_ratio": float(metrics["extreme_ratio"]),
            }
        )

    final_reference_shift = (
        float(
            np.mean(
                np.abs(
                    s_dyn[candidate_ids] - initial_reference[candidate_ids]
                )
            )
        )
        if candidate_set_size > 0
        else 0.0
    )
    return {
        "final_z": z,
        "initial_reference": initial_reference,
        "final_reference": s_dyn,
        "candidate_ids": candidate_ids.astype(int).tolist(),
        "touched_ids_by_round": touched_ids_by_round,
        "outreach_events": int(cumulative_outreach_events),
        "coverage": float(round_metrics[-1]["coverage"]),
        "mean_reference_shift": final_reference_shift,
        "round_metrics": round_metrics,
    }


def build_table_row(
    group,
    z,
    *,
    outreach_events,
    coverage,
    mean_reference_shift,
):
    metrics = SOURCE.compute_metrics_consistent(z)
    return {
        "group": group,
        "variance": float(metrics["variance"]),
        "extreme_ratio": float(metrics["extreme_ratio"]),
        "strong_ratio": float(metrics["strong_ratio"]),
        "moderate_neutral_ratio": float(
            metrics["moderate_neutral_ratio"]
        ),
        "outreach_events": int(outreach_events),
        "coverage": float(coverage),
        "mean_reference_shift": float(mean_reference_shift),
        "mean_opinion": float(metrics["mean_opinion"]),
        "opinion_sd": float(metrics["std_opinion"]),
    }


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Sequence[str]):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_round_trace(control_result, complete_result):
    rows = []
    control_rounds = control_result["round_metrics"]
    complete_rounds = complete_result["round_metrics"]
    for control_round, complete_round in zip(
        control_rounds, complete_rounds, strict=True
    ):
        rows.append(
            {
                "round": complete_round["round"],
                "touched_ids": json.dumps(
                    complete_round["touched_ids"],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "cumulative_outreach_events": complete_round[
                    "cumulative_outreach_events"
                ],
                "coverage": complete_round["coverage"],
                # control 始终为0；该字段报告 complete 的内部参考变化。
                "mean_reference_shift": complete_round[
                    "mean_reference_shift"
                ],
                "control_variance": control_round["variance"],
                "complete_variance": complete_round["variance"],
                "control_extreme_ratio": control_round["extreme_ratio"],
                "complete_extreme_ratio": complete_round["extreme_ratio"],
            }
        )
    return rows


def save_comparison_figure(table_rows):
    labels = [row["group"] for row in table_rows]
    x = np.arange(len(labels))
    colors = ["#7A7A7A", "#4C78A8", "#E45756"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    variances = [row["variance"] for row in table_rows]
    axes[0].bar(x, variances, color=colors, width=0.68)
    axes[0].set_xticks(x, labels, rotation=12, ha="right")
    axes[0].set_ylabel("Opinion variance")
    axes[0].set_title("Polarization")
    axes[0].grid(axis="y", linestyle=":", alpha=0.35)
    for xi, value in zip(x, variances, strict=True):
        axes[0].text(
            xi,
            value,
            f"{value:.6f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    extreme = np.array([row["extreme_ratio"] for row in table_rows])
    strong = np.array([row["strong_ratio"] for row in table_rows])
    neutral = np.array(
        [row["moderate_neutral_ratio"] for row in table_rows]
    )
    axes[1].bar(x, extreme, color="#D62728", label="Extreme")
    axes[1].bar(x, strong, bottom=extreme, color="#F2B134", label="Strong")
    axes[1].bar(
        x,
        neutral,
        bottom=extreme + strong,
        color="#59A14F",
        label="Moderate/neutral",
    )
    axes[1].set_xticks(x, labels, rotation=12, ha="right")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Population share")
    axes[1].set_title("Opinion-group composition")
    axes[1].legend(frameon=False, fontsize=8, loc="upper center")
    axes[1].grid(axis="y", linestyle=":", alpha=0.35)

    fig.suptitle("S4-mid minimal mechanism control", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def method_consistency_report_text(
    source_outreach_events,
    source_mean_reference_shift,
):
    """只报告来源差异；PDF 不参与代码公式或参数设定。"""
    return f"""S4 METHOD CONSISTENCY REPORT
============================

Code authority
--------------
The executable model uses only:
06_S4_targeted_outreach.py/s4_exposure_with_figures_color.py
The two PDFs were inspected only for reporting inconsistencies. No PDF statement was
used to change the 06 implementation, and none of the source files was modified.

Differences: 06 source vs 20260715.pdf
--------------------------------------
1. Initial opinions (main text p.10): the PDF specifies two truncated halves drawn
   from N(0.25,0.05) and N(0.75,0.05). 06 draws N(0.5,0.2), assigns 40 neutral
   minority nodes U(0.45,0.55), then evolves F0 through attraction, repulsion,
   self-interest and boundary rules for up to 1,000,000 interactions. S0 and S4 in
   06 receive evolved z_pre rather than the PDF's directly initialized bimodal vector.
2. Neutral-minority state entering Stage B (p.10): the PDF describes 4% initialized
   in [0.45,0.55] as stable middle references. In 06 they still pass through F0;
   Stage B uses their evolved z_pre values.
3. Susceptibility (pp.7,9): the PDF uses a time-invariant random trait q_i~U(0,1).
   06 computes degree*neighbor_weight/(w_self+degree*neighbor_weight), so it is a
   deterministic structural quantity given the shared network and weights.
4. Candidate set (p.9): the PDF reranks e_i(t)q_i each round and takes the top 60%
   of non-neutral-minority individuals. 06 scores
   extremity0*(0.5+0.5*susceptibility) once from common z_pre and fixes 600 nodes
   (60% of total N) for all rounds.
5. Iteration limits (p.10): the PDF says every simulation runs to convergence or a
   maximum of 2,000 iterations. 06 gives S0 at most 100 iterations and runs S4 for
   exactly 220 rounds without an early-convergence stop.
6. Internal-update target and strength (p.9, Eqs. 7-8): the PDF uses fixed g=0.5 and
   eta_i based on lambda_t warming to 0.22, with a 0.95 cap. 06 uses the dynamic
   target g_i=0.78*0.5+0.22*sample_mean and move_frac=D_t*R_i, with D_max=0.12,
   R_max=0.85 and max_move_fraction=0.20. Thus 0.22 has a different role.
7. Authority sample / RDN / AR: the PDF does not specify 06's 35-node sample
   (approximately half drawn from the opposite side), the authority/sample mixture,
   or the D_t and R_i construction that jointly determines recursive movement.
8. p_mix: the PDF's S4 equations do not contain 06's per-round, per-node random sample
   of size equal to degree, continuously mixed with fixed-neighbor input and capped at
   p_mix_max=0.006.
9. Post-touch external mechanisms (p.9, Eq. 9): the PDF gives one eta-weighted neutral
   guidance term. 06 instead reduces effective self-weight by 25% subject to a 0.50
   floor ratio and then applies opinion_boost=0.75 toward dynamic g_i after the FJ
   calculation. These 06 mechanisms are absent from the PDF equation.
10. Replications (pp.4,10): the PDF reports paired tests from 30 complete simulation
    replications. The 06 main routine runs one common F0/network and one low/mid/high
    S4 comparison; it has no 30-replication loop or Wilcoxon test.
11. Random seeds: the PDF does not report the exact values. 06 uses F0=42, WS=123,
    and S4 master_seed=20250101.
12. Mechanism-control contacts (p.5, Table 2): the PDF claims identical contact but
    lists 1,943 events for TSO-mid control and 1,810 for TSO-mid complete. The current
    06 original S4-mid run computes {int(source_outreach_events):,} events. The new
    event-plan experiment reports that computed 06 value for both groups rather than
    copying either PDF number.
13. Mean internal shift (p.5, Table 2): the PDF reports 0.104 for TSO-mid complete,
    whereas 06, under the requested definition (mean absolute candidate-reference
    change including untouched candidates), computes
    {float(source_mean_reference_shift):.17g} in this run.

Differences: 06 source vs SI.pdf
--------------------------------
1. Initial opinions (SI p.1): SI states two halves drawn from N(0.25,0.05) and
   N(0.75,0.05). 06 draws N(0.5,0.2), replaces 40 neutral-minority values by
   U(0.45,0.55), then evolves F0 through attraction, repulsion, self-interest and
   boundary rules for up to 1,000,000 interactions. Stage B uses evolved z_pre.
2. Neutral minority entering Stage B (SI p.1): SI implies the 4% nodes retain their
   initialized [0.45,0.55] opinions. In 06 they participate in F0 and Stage B receives
   their evolved z_pre values.
3. Susceptibility (SI pp.2,5): SI defines fixed q_i~U(0,1). 06 defines the structural
   quantity degree*neighbor_weight/(w_self+degree*neighbor_weight).
4. Candidate set (SI p.2): SI ranks e_i(t)q_i at each round and describes a dynamic
   top 60% of eligible nodes. 06 scores extremity0*(0.5+0.5*susceptibility) once from
   common z_pre and fixes 600 candidates (60% of total N), excluding stubborn nodes.
5. Iteration limits (SI pp.1,5): SI states a common maximum of 2,000 with convergence.
   06 uses at most 100 iterations for S0 and exactly 220 rounds for S4.
6. Internal-reference target and strength (SI p.2): SI uses fixed g=0.5 and a lambda_t
   schedule capped at 0.22. In 06, lambda_mix=0.22 mixes authority_value=0.5 with the
   mean of 35 sampled opinions; recursive movement is D_t*R_i, with D_max=0.12 and
   R_max=0.85.
7. Authority sampling / RDN / AR: SI does not specify 06's 35-node authority sample
   (about half from the opposite side), D/R response construction, or their exact
   roles in g_i and move_frac.
8. p_mix: SI does not specify 06's per-round, per-node random sample of size equal to
   node degree and its continuous network-input mixture, capped at 0.006.
9. Post-touch openness and direct opinion movement: SI omits the 25% effective
   self-weight reduction (with 0.50 floor ratio) and opinion_boost=0.75 applied after
   the FJ calculation.
10. Replications (SI p.2): SI states 30 complete replications. The 06 main routine
    executes one common F0/network and one low/mid/high comparison; it contains no
    30-replication loop or Wilcoxon test.
11. Random seeds: SI does not list the values. 06 uses F0=42, WS=123, and
    S4 master_seed=20250101.
12. Reported S4-mid mechanism totals (SI Table S7, p.5): SI reports 1,810 outreach
    events and coverage 0.947. The current 06 source run computes its own totals;
    those values are reported in the validation output rather than overwritten by SI.
"""


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) 直接复用 06 的 F0、WS 网络、S0/FJ 与固定候选集。
    _, z_pre, stubborn_mask = SOURCE.enhanced_polarization_model(seed=42)
    N = len(z_pre)
    neighbors_ws = SOURCE.watts_strogatz_neighbors(
        N, k=10, p_rewire=0.1, seed=123
    )
    z_s0, steps_s0, max_delta_s0, w_self_s0 = (
        SOURCE.fj_update_to_convergence(
            s_init=z_pre,
            neighbors=neighbors_ws,
            stubborn_mask=stubborn_mask,
            self_weight_normal=S4_MID_PARAMS["self_weight_normal"],
            self_weight_stubborn=S4_MID_PARAMS["self_weight_stubborn"],
            neighbor_weight=S4_MID_PARAMS["neighbor_weight"],
            max_steps=100,
            tol=1e-6,
        )
    )
    fixed_candidate_set = SOURCE.build_fixed_high_risk_candidate_set(
        z_pre=z_pre,
        neighbors=neighbors_ws,
        stubborn_mask=stubborn_mask,
        w_self=w_self_s0,
        neighbor_weight=S4_MID_PARAMS["neighbor_weight"],
        nudge_fraction=S4_MID_PARAMS["nudge_fraction"],
    )
    fixed_candidate_mask = np.asarray(
        fixed_candidate_set["candidate_mask"], dtype=bool
    )

    # 2) 先运行 06 原始 S4-mid，并记录其完整外生随机计划。
    original_result, rng_events = run_original_s4_mid_and_record_rng(
        z_pre,
        neighbors_ws,
        stubborn_mask,
        fixed_candidate_mask,
    )
    event_plan = build_event_plan_from_recorded_rng(
        rng_events,
        neighbors_ws,
        fixed_candidate_mask,
        original_result,
    )
    save_event_plan(event_plan)
    del rng_events
    event_plan = load_event_plan()  # 两个实验组使用同一份已保存计划

    # 3) 从完全相同输入重放；两次调用唯一差别是 update_reference。
    control_result = run_s4_mid_from_event_plan(
        z_pre,
        neighbors_ws,
        stubborn_mask,
        fixed_candidate_mask,
        event_plan,
        update_reference=False,
    )
    complete_result = run_s4_mid_from_event_plan(
        z_pre,
        neighbors_ws,
        stubborn_mask,
        fixed_candidate_mask,
        event_plan,
        update_reference=True,
    )

    original_metrics = SOURCE.compute_metrics_consistent(
        original_result["final_z"]
    )
    complete_metrics = SOURCE.compute_metrics_consistent(
        complete_result["final_z"]
    )

    # 4) 所有硬性断言先执行；失败时不导出结果表、轨迹、图或验证报告。
    same_candidates = (
        control_result["candidate_ids"]
        == complete_result["candidate_ids"]
        == event_plan["metadata"]["candidate_ids"]
    )
    assert same_candidates, "两个 S4 组的 candidate_ids 不完全相同。"

    same_touched_rounds = (
        control_result["touched_ids_by_round"]
        == complete_result["touched_ids_by_round"]
        == [row["touched_ids"] for row in event_plan["rounds"]]
    )
    assert same_touched_rounds, "两个 S4 组每轮 touched_ids 不完全相同。"

    assert (
        control_result["outreach_events"]
        == complete_result["outreach_events"]
    ), "两个 S4 组 outreach_events 不相同。"
    assert (
        control_result["coverage"] == complete_result["coverage"]
    ), "两个 S4 组 coverage 不相同。"
    assert (
        control_result["mean_reference_shift"] == 0.0
    ), "TSO-mid control 的 mean_reference_shift 不严格为0。"
    assert np.array_equal(
        control_result["final_reference"],
        control_result["initial_reference"],
    ), "TSO-mid control 的 final_reference 发生了变化。"

    variance_diff = abs(
        complete_metrics["variance"] - original_metrics["variance"]
    )
    extreme_diff = abs(
        complete_metrics["extreme_ratio"]
        - original_metrics["extreme_ratio"]
    )
    assert variance_diff <= 1e-8, (
        "TSO-mid complete 未复现 06 原始 S4-mid variance："
        f"diff={variance_diff:.12g}"
    )
    assert extreme_diff <= 1e-8, (
        "TSO-mid complete 未复现 06 原始 S4-mid extreme_ratio："
        f"diff={extreme_diff:.12g}"
    )
    assert np.allclose(
        complete_result["final_z"],
        original_result["final_z"],
        atol=1e-12,
        rtol=0.0,
    ), "TSO-mid complete 的 final_z 未逐元素复现 06。"
    assert np.allclose(
        complete_result["final_reference"],
        original_result["final_s_dyn"],
        atol=1e-12,
        rtol=0.0,
    ), "TSO-mid complete 的 final_reference 未逐元素复现 06。"

    table_rows = [
        build_table_row(
            "Control",
            z_s0,
            outreach_events=0,
            coverage=0.0,
            mean_reference_shift=0.0,
        ),
        build_table_row(
            "TSO-mid control",
            control_result["final_z"],
            outreach_events=control_result["outreach_events"],
            coverage=control_result["coverage"],
            mean_reference_shift=control_result[
                "mean_reference_shift"
            ],
        ),
        build_table_row(
            "TSO-mid complete",
            complete_result["final_z"],
            outreach_events=complete_result["outreach_events"],
            coverage=complete_result["coverage"],
            mean_reference_shift=complete_result[
                "mean_reference_shift"
            ],
        ),
    ]

    for row in table_rows:
        ratio_sum = (
            row["extreme_ratio"]
            + row["strong_ratio"]
            + row["moderate_neutral_ratio"]
        )
        assert abs(ratio_sum - 1.0) <= 1e-12, (
            f"{row['group']} 三类比例之和不等于1：{ratio_sum}"
        )

    # 5) 断言全部通过后，才导出最终结果。
    table_fields = [
        "group",
        "variance",
        "extreme_ratio",
        "strong_ratio",
        "moderate_neutral_ratio",
        "outreach_events",
        "coverage",
        "mean_reference_shift",
        "mean_opinion",
        "opinion_sd",
    ]
    write_csv(TABLE_PATH, table_rows, table_fields)

    round_trace_rows = build_round_trace(control_result, complete_result)
    round_trace_fields = [
        "round",
        "touched_ids",
        "cumulative_outreach_events",
        "coverage",
        "mean_reference_shift",
        "control_variance",
        "complete_variance",
        "control_extreme_ratio",
        "complete_extreme_ratio",
    ]
    write_csv(ROUND_TRACE_PATH, round_trace_rows, round_trace_fields)
    save_comparison_figure(table_rows)

    validation_text = f"""S4 MID MECHANISM VALIDATION
===========================
Source file: {SOURCE_FILE}
Source SHA256: {sha256_file(SOURCE_FILE)}
Event plan: {EVENT_PLAN_PATH}
S0 convergence: steps={steps_s0}, max_delta={max_delta_s0:.12g}

Same candidate set: PASS ({same_candidates})
Same touched node IDs and rounds: PASS ({same_touched_rounds})
Control outreach events: {control_result['outreach_events']}
Complete outreach events: {complete_result['outreach_events']}
Control coverage: {control_result['coverage']:.15g}
Complete coverage: {complete_result['coverage']:.15g}
Control mean reference shift exactly zero: PASS
Control final_reference equals initial_reference exactly: PASS

06 original S4-mid variance: {original_metrics['variance']:.17g}
Replayed complete variance: {complete_metrics['variance']:.17g}
Absolute variance difference: {variance_diff:.17g}
06 original S4-mid extreme_ratio: {original_metrics['extreme_ratio']:.17g}
Replayed complete extreme_ratio: {complete_metrics['extreme_ratio']:.17g}
Absolute extreme-ratio difference: {extreme_diff:.17g}
Complete group reproduces 06 S4-mid within 1e-8: PASS
All category-ratio sums equal 1: PASS
All required assertions: PASS
"""
    VALIDATION_PATH.write_text(validation_text, encoding="utf-8-sig")
    METHOD_REPORT_PATH.write_text(
        method_consistency_report_text(
            original_result["mechanism_summary"]["actual_touched_count"],
            complete_result["mean_reference_shift"],
        ),
        encoding="utf-8-sig",
    )

    print("\nTable 2: S4-mid minimal mechanism control")
    for row in table_rows:
        print(
            f"{row['group']:<18} "
            f"variance={row['variance']:.12f}  "
            f"extreme={row['extreme_ratio']:.3f}  "
            f"strong={row['strong_ratio']:.3f}  "
            f"moderate/neutral={row['moderate_neutral_ratio']:.3f}  "
            f"events={row['outreach_events']}  "
            f"coverage={row['coverage']:.6f}  "
            f"reference_shift={row['mean_reference_shift']:.12f}"
        )
    print(f"\nAll assertions passed. Outputs: {OUTPUT_DIR}")
    return table_rows


if __name__ == "__main__":
    main()
