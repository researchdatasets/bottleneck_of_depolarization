import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator  # ★ 新增这一行
# import scipy.stats as stats  # （可选）若需统计分析再启用
# -*- coding: utf-8 -*-
"""
增强版群体极化模型（含中立顽固者 & 调参版）：
- N = 1000
- 显式引入 40 个“中立顽固者”，长期停留在中间（0.4~0.6）
- 其余个体在 吸引 / 排斥 + 自利益 + 中立分化 等机制下演化
- 目标：形成类似“两极 + 少量中间”的分布
"""

import numpy as np
import matplotlib.pyplot as plt
# import scipy.stats as stats  # （可选）若需统计分析再启用
# 如果你的系统没有 SimHei 字体，出错的话可以把这两行注释掉
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def enhanced_polarization_model():
    """
    增强极化模型 - 引入少量“中立顽固者”
    本版本已经根据你上一次的运行表现做了调参：
    - 稍微降低容忍度 T_global
    - 稍微减弱吸引、增强排斥
    - 减少“大家都往温和靠”的力量
    """
    np.random.seed(42)
    N = 1000

    print("=" * 60)
    print("   增强极化模型 - 少量中立顽固者 + 统一容忍度（调参版）")
    print("=" * 60)

    # ---------- 1. 初始意见 & 中立顽固者 ----------
    # 初始意见：正态分布
    s_i = np.random.normal(0.5, 0.2, N)
    s_i = np.clip(s_i, 0, 1)

    # 固定 40 个“中立顽固者”（你可以自己改成 30~50）
    num_stubborn_neutral = 40
    stubborn_indices = np.random.choice(N, num_stubborn_neutral, replace=False)
    stubborn_mask = np.zeros(N, dtype=bool)
    stubborn_mask[stubborn_indices] = True

    # 顽固中立者初始意见集中在 0.45~0.55
    s_i[stubborn_mask] = np.random.uniform(0.45, 0.55, size=num_stubborn_neutral)

    # 当前意见（会被不断更新）
    z = s_i.copy()

    # ---------- 2. 核心参数设置（已经根据你之前结果调整过） ----------
    E = 0.12                 # 暴露度
    T_global = 0.17          # ★ 容忍度：从 0.20 降低 → 更容易触发排斥
    R_attraction = 0.13      # ★ 吸引响应度：略减弱
    R_repulsion = 0.40       # ★ 排斥响应度：略增强
    P_self_interest = 0.08   # ★ 自利益权重：略降低（减少往温和区拉的力）

    # 中立顽固者：响应度显著降低（很难被说服/带走）
    R_attraction_stubborn = 0.02
    R_repulsion_stubborn = 0.02

    print("核心参数设置:")
    print(f"  - 统一容忍度 T_global={T_global}")
    print(f"  - 吸引响应度 R_attraction={R_attraction}")
    print(f"  - 排斥响应度 R_repulsion={R_repulsion}")
    print(f"  - 经济自利益 P={P_self_interest}")
    print(f"  - 中立顽固者数量: {num_stubborn_neutral} 个")

    # 历史记录
    polarization_history = []  # 方差
    extreme_history = []       # 极端派比例
    moderate_history = []      # 温和派比例
    neutral_history = []       # 中立派比例
    interaction_count = {'attraction': 0, 'repulsion': 0}

    # 初始时对“温和吸引力”略微压制
    moderate_promotion = 0.9
    convergence_count = 0

    # ---------- 3. 主循环 ----------
    for step in range(1000000):
        # 随机选两个个体 i, j
        i, j = np.random.choice(N, 2, replace=False)
        d = abs(z[i] - z[j])  # 意见差距
        is_stubborn = stubborn_mask[i]

        # ---------- 定期统计整体情况 ----------
        if step % 20000 == 0:
            current_extreme = (np.sum(z < 0.2) + np.sum(z > 0.8)) / N
            current_moderate = (np.sum((z >= 0.2) & (z < 0.4)) +
                                np.sum((z > 0.6) & (z <= 0.8))) / N
            current_neutral = np.sum((z >= 0.4) & (z <= 0.6)) / N

            # 目标分布
            target_extreme = 0.35
            target_moderate = 0.40
            target_neutral = 0.05

            deviation = (abs(current_extreme - target_extreme) +
                         abs(current_moderate - target_moderate) +
                         abs(current_neutral - target_neutral)) / 3

            # ★ 更强地压制“温和派过多”的情况
            if current_moderate < 0.30:
                # 温和太少 → 给一点温和吸引力
                moderate_promotion = min(1.3, moderate_promotion + 0.08)
            elif current_moderate > 0.50:
                # 温和太多 → 削弱温和吸引力
                moderate_promotion = max(0.6, moderate_promotion - 0.10)

            # 收敛判定
            if deviation < 0.08:
                convergence_count += 1
            else:
                convergence_count = 0

            if convergence_count >= 3 and step > 300000:
                print(f"提前收敛于第 {step} 步")
                break

            # 记录过程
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

            if step % 100000 == 0:
                print(f"进度: {step / 10000:.0f} 万步 | "
                      f"极端: {extreme_history[-1] * 100:.1f}% | "
                      f"温和: {moderate_history[-1] * 100:.1f}% | "
                      f"中立: {neutral_history[-1] * 100:.1f}%")
                print(f"  当前 moderate_promotion = {moderate_promotion:.2f}")

        # ---------- 4. 经济自利益机制 ----------
        if np.random.random() < P_self_interest:
            if is_stubborn:
                # 顽固中立：自利益也只是把自己拉回 0.5 附近
                target = 0.5 + np.random.normal(0, 0.02)
            else:
                # 普通个体：根据位置不同，往中间或略极端调整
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
                    # ★ 中间区域：不再“强行大量往温和靠”
                    r = np.random.random()
                    if r < 0.4:
                        # 40%：往温和区 0.35 / 0.65
                        if z[i] < 0.5:
                            target = 0.35 + np.random.normal(0, 0.06)
                        else:
                            target = 0.65 + np.random.normal(0, 0.06)
                    elif r < 0.8:
                        # 40%：保持原意见
                        target = z[i]
                    else:
                        # 20%：小概率往更偏一点的 0.2 / 0.8
                        if z[i] < 0.5:
                            target = 0.20 + np.random.normal(0, 0.05)
                        else:
                            target = 0.80 + np.random.normal(0, 0.05)

            if is_stubborn:
                delta = R_attraction_stubborn * (target - z[i]) * 0.8
            else:
                delta = R_attraction * (target - z[i]) * 0.8

            z[i] = np.clip(z[i] + delta, 0, 1)
            continue  # 本轮只做自利益，不再社交交互

        # ---------- 5. 社会交互：吸引 & 排斥 ----------
        interaction_prob = (0.5) ** (d / E)

        if np.random.random() < interaction_prob:
            # 根据是否为顽固者选不同响应度
            if is_stubborn:
                R_attr = R_attraction_stubborn
                R_rep = R_repulsion_stubborn
            else:
                R_attr = R_attraction
                R_rep = R_repulsion

            if d <= T_global:
                # 吸引
                interaction_count['attraction'] += 1
                delta = R_attr * (z[j] - z[i]) * (moderate_promotion if not is_stubborn else 1.0)
                z[i] = np.clip(z[i] + delta, 0, 1)
            else:
                # 排斥
                interaction_count['repulsion'] += 1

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

                # 排斥后的温和派锚定：略减弱概率
                if (not is_stubborn) and (
                    (0.25 <= z[i] <= 0.35) or (0.65 <= z[i] <= 0.75)
                ) and np.random.random() < 0.25:  # 原来是 0.3
                    if 0.25 <= z[i] <= 0.35:
                        z[i] = 0.30
                    else:
                        z[i] = 0.70

        # ---------- 6. 智能边界控制 ----------
        # 稍微减弱“把极端往回拽”的频率，让两端多保留一点
        boundary_prob = 0.20   # 原来 0.25

        if not is_stubborn:
            # 极端向左：推向温和左
            if z[i] < 0.15 and np.random.random() < boundary_prob:
                push_distance = min(0.08, 0.23 - z[i])  # 推到约 0.23
                z[i] = np.clip(z[i] + push_distance, 0, 1)

            # 极端向右：推向温和右
            elif z[i] > 0.85 and np.random.random() < boundary_prob:
                push_distance = min(0.08, z[i] - 0.77)  # 推到约 0.77
                z[i] = np.clip(z[i] - push_distance, 0, 1)

            # 中立区域分化：只对非顽固中立者
            elif 0.4 <= z[i] <= 0.6 and np.random.random() < 0.15:
                if np.random.random() < 0.5:
                    z[i] = np.clip(z[i] - 0.15, 0.2, 0.4)
                else:
                    z[i] = np.clip(z[i] + 0.15, 0.6, 0.8)
        else:
            # 顽固中立：偶尔往 0.5 拉回，避免数值飘太远
            if 0.4 <= z[i] <= 0.6 and np.random.random() < 0.1:
                z[i] = 0.5 + np.random.normal(0, 0.02)
            # 如果已经跑出中立区，就慢慢拉回
            if z[i] < 0.4:
                z[i] = min(0.4, z[i] + 0.02)
            elif z[i] > 0.6:
                z[i] = max(0.6, z[i] - 0.02)

    # ---------- 7. 交互统计 ----------
    total_interactions = interaction_count['attraction'] + interaction_count['repulsion']
    if total_interactions > 0:
        attraction_ratio = interaction_count['attraction'] / total_interactions
        repulsion_ratio = interaction_count['repulsion'] / total_interactions
        print(f"\n交互统计: 吸引 {attraction_ratio * 100:.1f}% vs 排斥 {repulsion_ratio * 100:.1f}%")
        print(f"排斥/吸引比率: {repulsion_ratio / attraction_ratio:.2f}")

    # 返回所有需要的量
    return (s_i, z, polarization_history, extreme_history,
            moderate_history, neutral_history, interaction_count,
            stubborn_mask)


def analyze_enhanced_results(initial,
                             final,
                             polarization_hist,
                             extreme_hist,
                             moderate_hist,
                             neutral_hist,
                             interaction_count,
                             stubborn_mask=None):
    """分析增强模型结果并画图"""
    N = len(final)

    # 集群划分
    extreme_left = final[final < 0.2]
    strong_left = final[(final >= 0.2) & (final < 0.4)]
    center = final[(final >= 0.4) & (final <= 0.6)]
    strong_right = final[(final > 0.6) & (final <= 0.8)]
    extreme_right = final[final > 0.8]

    # 顽固中立者的最终中立情况
    if stubborn_mask is not None:
        stubborn_final = final[stubborn_mask]
        stubborn_center = np.sum((stubborn_final >= 0.4) & (stubborn_final <= 0.6))
        print(f"\n中立顽固者最终仍处于中立区(0.4~0.6)的数量: "
              f"{stubborn_center} / {np.sum(stubborn_mask)}")

    # ===== 画图 =====
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('群体极化模型分析结果', fontsize=16, fontweight='bold')

    # 1. 极化过程演化
    ax1 = axs[0, 0]
    steps = np.arange(len(polarization_hist)) * 20000
    steps_display = steps / 10000  # 转成“万步”

    ax1.plot(steps_display, polarization_hist,
             'r-', linewidth=2, label='极化指数(方差)')
    ax1.plot(steps_display, extreme_hist,
             'darkred', linestyle='--', alpha=0.8, label='极端派')
    ax1.plot(steps_display, moderate_hist,
             'orange', linestyle='--', alpha=0.8, label='温和派')
    ax1.plot(steps_display, neutral_hist,
             'green', linestyle='--', alpha=0.8, label='中立派')

    ax1.set_xlabel('迭代步数 (万步)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('比例/指数', fontsize=12, fontweight='bold')
    ax1.set_title('极化过程演化', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # 目标线：极端 0.35、温和 0.40、中立 0.05
    ax1.axhline(y=0.35, color='purple', linestyle=':', alpha=0.7)
    ax1.axhline(y=0.40, color='orange', linestyle=':', alpha=0.7)
    ax1.axhline(y=0.05, color='green', linestyle=':', alpha=0.7)

    # 2. 分布对比直方图
    ax2 = axs[0, 1]
    bins = np.linspace(0, 1, 25)
    ax2.hist(initial, bins=bins, alpha=0.7,
             label='初始分布', color='blue', density=True)
    ax2.hist(final, bins=bins, alpha=0.7,
             label='最终分布', color='red', density=True)
    ax2.set_xlabel('意见值', fontsize=12, fontweight='bold')
    ax2.set_ylabel('概率密度', fontsize=12, fontweight='bold')
    ax2.set_title('意见分布演化对比', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    regions = [(0, 0.2, '极端左倾'),
               (0.2, 0.4, '温和左倾'),
               (0.4, 0.6, '中立'),
               (0.6, 0.8, '温和右倾'),
               (0.8, 1.0, '极端右倾')]
    colors = ['#FF6B6B', '#FFD166', '#06D6A0', '#118AB2', '#073B4C']

    for (start, end, label), color in zip(regions, colors):
        ax2.axvspan(start, end, alpha=0.2, color=color)

    # 3. 最终集群分布饼图
    ax3 = axs[1, 0]
    clusters = [extreme_left, strong_left, center, strong_right, extreme_right]
    labels = ['极端左倾\n(<0.2)',
              '温和左倾\n(0.2-0.4)',
              '中立\n(0.4-0.6)',
              '温和右倾\n(0.6-0.8)',
              '极端右倾\n(>0.8)']
    sizes = [len(cluster) for cluster in clusters]

    ax3.pie(sizes,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            textprops={'fontsize': 9})
    ax3.set_title('最终意见集群分布', fontsize=14, fontweight='bold')

    # 4. 分布密度曲线（KDE）
    ax4 = axs[1, 1]
    x = np.linspace(0, 1, 200)

    kde_initial = stats.gaussian_kde(initial)
    kde_final = stats.gaussian_kde(final)

    ax4.plot(x, kde_initial(x),
             'b-', linewidth=2, label='初始分布', alpha=0.7)
    ax4.plot(x, kde_final(x),
             'r-', linewidth=2, label='最终分布', alpha=0.7)
    ax4.fill_between(x, kde_initial(x),
                     alpha=0.3, color='blue', label='初始分布区域')
    ax4.fill_between(x, kde_final(x),
                     alpha=0.3, color='red', label='最终分布区域')

    ax4.set_xlabel('意见值', fontsize=12, fontweight='bold')
    ax4.set_ylabel('概率密度', fontsize=12, fontweight='bold')
    ax4.set_title('意见分布密度曲线', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)

    for (start, end, label), color in zip(regions, colors):
        ax4.axvspan(start, end, alpha=0.1, color=color)

    plt.tight_layout()
    plt.show()

    # ===== 文字分析 =====
    total_extreme = len(extreme_left) + len(extreme_right)
    total_moderate = len(strong_left) + len(strong_right)
    total_neutral = len(center)

    actual_polarization = total_extreme / N
    actual_moderate = total_moderate / N
    actual_neutral = total_neutral / N

    total_interactions = interaction_count['attraction'] + interaction_count['repulsion']
    if total_interactions > 0:
        repulsion_ratio = interaction_count['repulsion'] / total_interactions
        attraction_ratio = interaction_count['attraction'] / total_interactions
        repulsion_attraction_ratio = repulsion_ratio / attraction_ratio
    else:
        repulsion_attraction_ratio = 0

    # 目标达成度（0~100 分）
    polarization_achievement = max(
        0, (1 - abs(actual_polarization - 0.35) / 0.35) * 100)
    moderate_achievement = max(
        0, (1 - abs(actual_moderate - 0.40) / 0.40) * 100)
    neutral_achievement = max(
        0, (1 - abs(actual_neutral - 0.05) / 0.05) * 100)
    overall_achievement = (
        polarization_achievement +
        moderate_achievement +
        neutral_achievement
    ) / 3

    analysis_text = f"""
增强极化分析 (N={N})
===================

🎯 目标设定:
• 极化水平: 30-40% (目标 35%)
• 温和派比例: ~40%
• 中立派比例: ~5% (中立顽固者 + 少量普通中立)

📊 实际结果:
• 极端意见: {total_extreme} 人 ({actual_polarization * 100:.1f}%)
• 温和极化: {total_moderate} 人 ({actual_moderate * 100:.1f}%)
• 中立意见: {total_neutral} 人 ({actual_neutral * 100:.1f}%)

📈 详细分布:
• 极端左倾: {len(extreme_left)} 人 ({len(extreme_left) / N * 100:.1f}%)
• 温和左倾: {len(strong_left)} 人 ({len(strong_left) / N * 100:.1f}%)
• 中立: {len(center)} 人 ({len(center) / N * 100:.1f}%)
• 温和右倾: {len(strong_right)} 人 ({len(strong_right) / N * 100:.1f}%)
• 极端右倾: {len(extreme_right)} 人 ({len(extreme_right) / N * 100:.1f}%)

⚡ 交互机制:
• 吸引交互: {interaction_count['attraction']} 次
• 排斥交互: {interaction_count['repulsion']} 次
• 排斥/吸引比率: {repulsion_attraction_ratio:.2f}

⭐ 目标达成度:
• 极化目标: {polarization_achievement:.1f}%
• 温和派目标: {moderate_achievement:.1f}%
• 中立派目标: {neutral_achievement:.1f}%
• 综合达成: {overall_achievement:.1f}%

{ "✅ 成功达成目标!" if overall_achievement > 75 else "⚠️ 需要进一步优化" }
"""

    print("\n" + "=" * 60)
    print("           增强极化模型分析结果")
    print("=" * 60)
    print(analysis_text)

    if overall_achievement < 70:
        print("\n简单调参建议：")
        if actual_moderate < 0.30:
            print("• 温和派太少：可以稍微把 P_self_interest 调大一点；")
        if actual_polarization < 0.25:
            print("• 极端太少：可以再把 T_global 调低一点 或 R_repulsion 调高一点；")
        if actual_polarization > 0.45:
            print("• 极端太多：可以把 T_global 调高一点 或 R_repulsion 调低一点；")
import numpy as np
import matplotlib.pyplot as plt


# ================================
# 模块 3：FJ 控制组基线 S0（对齐主流 FJ 文献呈现方式）
# 说明：
# 1) 不再绘制“方差-迭代步”曲线（论文中通常更关注收敛前 vs 收敛后）
# 2) 不引入“学习率/步长”参数，采用标准 FJ 同步更新并迭代至收敛
# 3) 输出：收敛前后意见分布（直方图）+ 指标（方差/极端派等）+ 收敛前后“箭头效果图”（centrality- opinion）
# ================================

from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter

def configure_matplotlib_fonts():
    """
    尽量自动选择可用的中文字体，避免出现 DejaVu Sans 缺字导致中文标题/标签不显示。
    """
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


def watts_strogatz_neighbors(N, k, p_rewire, seed=123):
    """
    生成 Watts–Strogatz 小世界网络的邻接表（不依赖 networkx）。
    k 必须为偶数。
    """
    rng = np.random.default_rng(seed)
    neighbors = [set() for _ in range(N)]
    half = k // 2

    # 先建环形规则网络
    for i in range(N):
        for d in range(1, half + 1):
            j = (i + d) % N
            neighbors[i].add(j)
            neighbors[j].add(i)

    # 再按概率重连（保持无自环/无重复边）
    for i in range(N):
        for d in range(1, half + 1):
            j = (i + d) % N
            if rng.random() < p_rewire:
                # 删除原边
                if j in neighbors[i]:
                    neighbors[i].remove(j)
                if i in neighbors[j]:
                    neighbors[j].remove(i)

                # 重新选择新端点
                forbidden = neighbors[i] | {i}
                candidates = np.array([x for x in range(N) if x not in forbidden], dtype=int)
                new_j = int(rng.choice(candidates))
                neighbors[i].add(new_j)
                neighbors[new_j].add(i)
    return neighbors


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
    """
    标准 FJ 同步更新（无学习率/步长），迭代到收敛：
      z_i(t+1) = (w_i*s_i + sum_j w_ij*z_j(t)) / (w_i + sum_j w_ij)
    其中：
      - s_i 为“固有意见/初始意见”（这里就是 Stage A 输出作为 FJ 输入）
      - w_i 为自权重（顽固者更大）
      - w_ij 为邻居边权（此处统一 neighbor_weight）
    """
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
                # 孤立点：保持自身固有意见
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

    # 未在 max_steps 内收敛，也返回最后一步
    return z, max_steps, max_delta, w_self


def compute_metrics(x):
    """
    输出与你论文一致的三类比例 + 方差（极化指数）。
    """
    x = np.asarray(x, dtype=float)
    var = float(np.var(x))
    extreme = float(np.mean((x < 0.2) | (x > 0.8)))
    strong  = float(np.mean((x < 0.4) | (x > 0.6)))
    moderate_neutral = float(np.mean((x >= 0.4) & (x <= 0.6)))
    return var, extreme, strong, moderate_neutral


def plot_pre_post_and_effect(
    s_pre,
    z_post,
    neighbors,
    stubborn_mask,
    w_self,
    neighbor_weight,
    title_prefix,
    bins=20,
):
    """画一张 1×2 的“收敛前后效果图”。

    - 左图：意见分布对比（FJ 前输入 s vs FJ 收敛后 z*），两组直方图叠加在同一张图里。
    - 右图：centrality–opinion 的“箭头效果图”（从 s 指向 z*），颜色表示易感性 susceptibility（越高越容易被影响）。

    说明：
    - 这里的 centrality 用“度中心性”作为轻量代理（数值大约 ~k/(N-1)，与你截图中的 0.006~0.013 同量级）。
    - susceptibility 用“邻居影响占比”作代理：
        sus_i = (deg_i*w_n) / (w_self_i + deg_i*w_n)
      直观含义：越容易被邻居带动，sus 越大；顽固者因为 w_self 更大，sus 往往更小。
    """
    s_pre = np.asarray(s_pre, dtype=float)
    z_post = np.asarray(z_post, dtype=float)
    N = len(s_pre)

    # 邻居度数
    deg = np.array([len(neighbors[i]) for i in range(N)], dtype=float)

    # centrality：度中心性（归一化到 [0,1]，但因为 N 大，所以值会很小）
    centrality = deg / max(N - 1, 1)

    # w_self：既支持标量也支持数组
    w_self_arr = np.asarray(w_self, dtype=float)
    if w_self_arr.ndim == 0:
        w_self_arr = np.full(N, float(w_self_arr))

    # susceptibility：邻居影响占比
    susceptibility = (deg * neighbor_weight) / (w_self_arr + deg * neighbor_weight + 1e-12)

    # 画图
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # 颜色风格：参考你给的论文图（蓝→绿→黄→红，低易感=蓝，高易感=红）
    # 注意：这里只是“可视化映射”，不是额外的动力学机制（不涉及学习率）。
    sus_cmap = plt.get_cmap("Spectral_r")
    sus_norm = plt.Normalize(
        vmin=float(np.min(susceptibility)),
        vmax=float(np.max(susceptibility)),
    )

    # (1) pre vs post histogram（叠加到同一张图里）
    ax = axes[0]
    # 统一 bins，保证“前/后”是同一套柱子边界，便于对比
    if isinstance(bins, int):
        bin_edges = np.linspace(0.0, 1.0, bins + 1)
    else:
        bin_edges = bins

    # 直方图配色：与论文风格一致（蓝 vs 橙），叠加后仍能清楚区分
    ax.hist(
        s_pre,
        bins=bin_edges,
        alpha=0.60,
        color="#2c7bb6",
        edgecolor="none",
        label="FJ 前（输入 s）",
    )
    ax.hist(
        z_post,
        bins=bin_edges,
        alpha=0.60,
        color="#fdae61",
        edgecolor="none",
        label="FJ 后（收敛 z*）",
    )
    ax.set_xlabel("意见值")
    ax.set_ylabel("人数")
    ax.set_title(f"{title_prefix}: 收敛前后分布（叠加）")
    ax.legend(frameon=False)

    # (2) effect plot：每个节点从 s → z* 的“位移箭头”
    ax2 = axes[1]
    # 为了让图更像论文：用水平箭头（只画 x 方向变化），y 用 centrality 固定
    # 颜色：susceptibility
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

    # 画箭头（从 s_pre 指向 z_post）
    # 说明：箭头太密会糊，所以每隔一定步长抽样
    step = max(1, N // 350)  # 约 300~400 个箭头
    for i in range(0, N, step):
        arrow_color = sus_cmap(sus_norm(susceptibility[i]))
        ax2.annotate(
            "",
            xy=(z_post[i], centrality[i]),
            xytext=(s_pre[i], centrality[i]),
            arrowprops=dict(
                arrowstyle="->",
                lw=0.8,
                alpha=0.75,
                color=arrow_color,
            ),
        )

    ax2.set_xlabel("意见值")
    ax2.set_ylabel("中心性（度中心性）")
    ax2.set_title(f"{title_prefix}: 收敛前后变化（箭头：s→z*）")

    # 加入 0.2 / 0.8 / 0.5 的参考线（与你论文的阈值一致）
    for x, ls in [(0.2, ":"), (0.8, ":"), (0.5, "--")]:
        ax2.axvline(x, linestyle=ls, linewidth=1.0, alpha=0.8)

    cbar = plt.colorbar(sc, ax=ax2)
    cbar.set_label("易感性（susceptibility）")

    plt.tight_layout()
    plt.show()
def run_fj_S0_baseline(z_pre, stubborn_mask):
    """
    统一封装：用同一张基线网络（WS），对 z_pre（来自 Stage A 的极化状态）做 FJ 收敛更新。
    """
    # ===== 你论文中 S0 的核心参数（可在此微调）=====
    k = 10
    p_rewire = 0.1
    self_weight_normal   = 150.0
    self_weight_stubborn = 300.0
    neighbor_weight      = 0.5
    max_steps = 100
    tol = 1e-6

    neighbors = watts_strogatz_neighbors(len(z_pre), k, p_rewire, seed=123)

    z_post, steps, max_delta, w_self = fj_update_to_convergence(
        s_init=z_pre,
        neighbors=neighbors,
        stubborn_mask=stubborn_mask,
        self_weight_normal=self_weight_normal,
        self_weight_stubborn=self_weight_stubborn,
        neighbor_weight=neighbor_weight,
        max_steps=max_steps,
        tol=tol,
    )
    return z_post, steps, max_delta, neighbors, w_self, neighbor_weight


def analyze_and_plot_S0(z_pre, z_post, neighbors, stubborn_mask, w_self, neighbor_weight):
    """
    控制台输出“收敛前 vs 收敛后”指标；并绘图（分布 + 箭头图）。
    """
    var_pre, ext_pre, strong_pre, mid_pre = compute_metrics(z_pre)
    var_post, ext_post, strong_post, mid_post = compute_metrics(z_post)

    print("\n================ FJ 控制组 S0 基线结果 ================")
    print(f"方差（极化指数）: 之前 = {var_pre:.4f}  →  之后 = {var_post:.4f}")
    print(f"极端派比例      : 之前 = {ext_pre:.3f}  →  之后 = {ext_post:.3f}")
    print(f"强倾向派比例    : 之前 = {strong_pre:.3f}  →  之后 = {strong_post:.3f}")
    print(f"温和/中立比例   : 之前 = {mid_pre:.3f}  →  之后 = {mid_post:.3f}")
    print("（解读：若方差与极端派下降，但“强倾向派”上升，通常代表“从极端回落到强倾向”的缓和，而非完全去极化。）")

    plot_pre_post_and_effect(
        s_pre=z_pre,
        z_post=z_post,
        neighbors=neighbors,
        stubborn_mask=stubborn_mask,
        w_self=w_self,
        neighbor_weight=neighbor_weight,
        bins=20,
        title_prefix="FJ 控制组 S0"
    )


# ----------------------------
# 主程序：Stage A → S0（FJ）
# ----------------------------
def main():
    configure_matplotlib_fonts()

    # 1) 阶段 A：先把群体推到“极化状态”（你的既有代码）
    #    注意：你“开始极化”函数在不同版本里，可能返回 5 个值或 8 个值。
    #    这里用“兼容式解包”，只取我们后续 S0 所必需的：
    #      - opinions_init（innate / 初始意见）
    #      - opinions_final（极化后的意见，作为 FJ 的输入）
    #      - stubborn_mask（顽固中立者掩码，用于设置更高的自权重）
    out = enhanced_polarization_model()
    if not isinstance(out, (tuple, list)):
        raise TypeError(
            "enhanced_polarization_model() 应该返回 (opinions_init, opinions_final, ...) 的元组/列表；"
            "但现在返回了非序列对象。请把你的‘开始极化’函数返回值改为 tuple。"
        )

    # 兼容：前两个通常是 opinions_init / opinions_final
    if len(out) < 2:
        raise ValueError(
            f"enhanced_polarization_model() 返回值长度过短：len={len(out)}，至少应包含 opinions_init 与 opinions_final"
        )
    opinions_init = out[0]
    opinions_final = out[1]

    # 兼容：从返回值里找到 stubborn_mask（bool 且长度=N 的 numpy 数组）
    stubborn_mask = None
    try:
        N = len(opinions_final)
    except Exception:
        N = None

    for item in out:
        if isinstance(item, np.ndarray) and item.dtype == bool:
            if (N is None) or (item.shape == (N,)):
                stubborn_mask = item
                break
    if stubborn_mask is None:
        # 如果你的版本没有返回 stubborn_mask，就默认“没有顽固中立者”
        stubborn_mask = np.zeros(len(opinions_final), dtype=bool)

    # 2) 阶段 B：S0（FJ 基线）：用 Stage A 的 opinions_final 作为 FJ 的输入
    z_pre = opinions_final.copy()
    z_post, steps, max_delta, neighbors, w_self, neighbor_weight = run_fj_S0_baseline(z_pre, stubborn_mask)

    print(f"\nFJ 基线收敛：step = {steps}, max_delta = {max_delta:.6g}")

    # 3) 输出与绘图：仅保留“前后分布 + 指标 + 箭头效果图”
    analyze_and_plot_S0(z_pre, z_post, neighbors, stubborn_mask, w_self, neighbor_weight)


if __name__ == "__main__":
    main()