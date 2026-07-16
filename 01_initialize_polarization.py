import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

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
import scipy.stats as stats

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


if __name__ == "__main__":
    print("开始运行增强极化模型...")
    results = enhanced_polarization_model()
    analyze_enhanced_results(*results)
