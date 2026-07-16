# -*- coding: utf-8 -*-

import os
import importlib.util
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontManager
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D


# =========================================================
# 1. 从 F0 极化生成代码中导入 enhanced_polarization_model()
# =========================================================
# 说明：
# 1. 本文件需要和 “开始极化.py” 或 “8开始极化.py” 放在同一个文件夹下。
# 2. 极化生成文件中必须已经定义 enhanced_polarization_model()。
# 3. 由于文件名可能包含中文或以数字开头，这里使用 importlib 读取。

candidate_filenames = [
    "开始极化.py",
    "8开始极化.py"
]

current_dir = os.path.dirname(os.path.abspath(__file__))

f0_file_path = None
for filename in candidate_filenames:
    temp_path = os.path.join(current_dir, filename)
    if os.path.exists(temp_path):
        f0_file_path = temp_path
        break

if f0_file_path is None:
    raise FileNotFoundError(
        "未找到 F0 极化生成文件。\n"
        "请确认当前 小世界网络图.py 与 开始极化.py 位于同一文件夹。\n"
        f"当前查找目录为：{current_dir}\n"
        f"已尝试查找文件名：{candidate_filenames}"
    )

spec = importlib.util.spec_from_file_location("f0_model", f0_file_path)
f0_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f0_model)

if not hasattr(f0_model, "enhanced_polarization_model"):
    raise AttributeError(
        f"{os.path.basename(f0_file_path)} 中没有找到 enhanced_polarization_model() 函数，"
        "请确认函数名是否与代码一致。"
    )

enhanced_polarization_model = f0_model.enhanced_polarization_model

print(f"已成功导入 F0 极化生成函数：{f0_file_path}")


# =========================================================
# 2. 中文字体设置
# =========================================================
def set_chinese_font():
    font_names = [f.name for f in FontManager().ttflist]
    chinese_fonts = [
        'SimHei',
        'Microsoft YaHei',
        'DengXian',
        'Heiti TC',
        'WenQuanYi Micro Hei',
        'Noto Sans CJK SC'
    ]

    for font in chinese_fonts:
        if font in font_names:
            plt.rcParams['font.sans-serif'] = [font]
            break
    else:
        print("警告：未找到指定中文字体，中文可能显示异常。")
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

    plt.rcParams['axes.unicode_minus'] = False


set_chinese_font()


# =========================================================
# 3. 基于 F0 双峰极化状态分别绘制 WS 小世界网络图与 F0 意见分布图
# =========================================================
def plot_ws_network_under_f0(
        final_opinions,
        k=10,
        p_rewire=0.1,
        seed=42,
        network_save_name="ws_network_under_F0_polarized_network",
        hist_save_name="F0_opinion_distribution",
        edge_sample_frac=0.30
):
    """
    基于真实 F0 双峰极化状态分别输出两张图：

    图1：F0 双峰极化状态下的 Watts-Strogatz 小世界网络结构图。
         节点颜色按意见区间分段显示，图例标明具体意见区间。

    图2：F0 意见分布图。
         用于单独展示 F0 的双峰极化状态。

    节点位置仅用于可视化，不参与模型计算。
    网络图中的边为抽样展示，网络统计仍基于完整网络计算。
    """

    rng = np.random.default_rng(seed)

    final_opinions = np.asarray(final_opinions)
    N = len(final_opinions)

    # ---------- 构建 Watts-Strogatz 小世界网络 ----------
    G = nx.watts_strogatz_graph(N, k, p_rewire, seed=seed)

    print()
    print("=== F0 极化状态下的 Watts-Strogatz 小世界网络 ===")
    print(f"节点数量 N: {N}")
    print(f"平均度 k: {k}")
    print(f"重连概率 p: {p_rewire}")
    print(f"网络边数: {G.number_of_edges()}")
    print(f"网络密度: {nx.density(G):.4f}")
    print(f"平均聚类系数: {nx.average_clustering(G):.3f}")
    print(f"平均最短路径长度: {nx.average_shortest_path_length(G):.3f}")

    # ---------- F0 指标 ----------
    extreme = np.mean((final_opinions < 0.2) | (final_opinions > 0.8))
    strong = np.mean(
        ((final_opinions >= 0.2) & (final_opinions < 0.4)) |
        ((final_opinions > 0.6) & (final_opinions <= 0.8))
    )
    neutral = np.mean((final_opinions >= 0.4) & (final_opinions <= 0.6))

    print(f"F0 极端区占比: {extreme:.3f}")
    print(f"F0 强倾向区占比: {strong:.3f}")
    print(f"F0 温和/中立区占比: {neutral:.3f}")

    # ---------- 分段颜色与区间标签 ----------
    category_info = [
        (
            "极端左侧\nx < 0.2",
            final_opinions < 0.2,
            "#b2182b"
        ),
        (
            "强倾向左侧\n0.2 ≤ x < 0.4",
            (final_opinions >= 0.2) & (final_opinions < 0.4),
            "#ef8a62"
        ),
        (
            "温和/中立\n0.4 ≤ x ≤ 0.6",
            (final_opinions >= 0.4) & (final_opinions <= 0.6),
            "#d9d9d9"
        ),
        (
            "强倾向右侧\n0.6 < x ≤ 0.8",
            (final_opinions > 0.6) & (final_opinions <= 0.8),
            "#67a9cf"
        ),
        (
            "极端右侧\nx > 0.8",
            final_opinions > 0.8,
            "#2166ac"
        ),
    ]

    # ---------- 布局设置 ----------
    # 横向位置与意见值弱相关，使 F0 双峰结构可见；
    # 同时加入随机扰动和 spring_layout 调整，避免画成完全人为的左右两团。
    x_init = 1.55 * (final_opinions - 0.5) + rng.normal(0, 0.42, N)
    y_init = rng.normal(0, 0.58, N)

    pos_init = {
        i: np.array([x_init[i], y_init[i]])
        for i in range(N)
    }

    pos = nx.spring_layout(
        G,
        pos=pos_init,
        seed=seed,
        k=0.060,
        iterations=70
    )

    # 适当压缩整体布局，避免网络过度松散。
    for node in pos:
        pos[node] = pos[node] * 0.82

    # ---------- 抽样显示边 ----------
    all_edges = list(G.edges())
    sample_size = int(len(all_edges) * edge_sample_frac)

    if sample_size < len(all_edges):
        sampled_edge_idx = rng.choice(
            len(all_edges),
            size=sample_size,
            replace=False
        )
        display_edges = [all_edges[i] for i in sampled_edge_idx]
    else:
        display_edges = all_edges

    print(
        f"图中展示边数: {len(display_edges)} / {len(all_edges)} "
        f"({len(display_edges) / len(all_edges):.1%})"
    )

    output_dir = os.path.dirname(os.path.abspath(__file__))

    # =====================================================
    # 图1：单独输出小世界网络结构图
    # =====================================================
    fig_net, ax_net = plt.subplots(figsize=(8.8, 5.8), dpi=300)

    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=display_edges,
        ax=ax_net,
        edge_color="gray",
        width=0.18,
        alpha=0.1
    )

    for label, mask, color in category_info:
        nodes_in_cat = np.where(mask)[0].tolist()
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=nodes_in_cat,
            node_color=color,
            node_size=28,
            alpha=0.92,
            linewidths=0,
            ax=ax_net
        )

    ax_net.text(
        0.985,
        0.965,
        f"N={N},  k={k},  p={p_rewire}",
        transform=ax_net.transAxes,
        ha="right",
        va="top",
        fontsize=9
    )

    ax_net.set_axis_off()

    # 图例：放在网络图下方，并明确标注意见区间。
    legend_handles = [
        mpatches.Patch(color=color, label=label)
        for label, mask, color in category_info
    ]

    edge_handle = Line2D(
        [0],
        [0],
        color="gray",
        lw=1,
        alpha=0.5,
        label="互动连接"
    )

    legend_handles.append(edge_handle)

    ax_net.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False,
        fontsize=8,
        handlelength=1.2,
        columnspacing=1.4,
        labelspacing=1.0
    )

    plt.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.96,
        bottom=0.20
    )

    network_png_path = os.path.join(output_dir, f"{network_save_name}.png")
    network_svg_path = os.path.join(output_dir, f"{network_save_name}.svg")

    plt.savefig(network_png_path, dpi=600, bbox_inches="tight")
    plt.savefig(network_svg_path, bbox_inches="tight")
    plt.show()

    print()
    print(f"网络图 PNG 已保存至: {network_png_path}")
    print(f"网络图 SVG 已保存至: {network_svg_path}")

    # =====================================================
    # 图2：单独输出 F0 意见分布图
    # =====================================================
    fig_hist, ax_hist = plt.subplots(figsize=(6.2, 4.2), dpi=300)

    bins = np.linspace(0, 1, 31)

    # 背景区间与网络节点颜色保持一致。
    ax_hist.axvspan(0.0, 0.2, color="#b2182b", alpha=0.16, linewidth=0)
    ax_hist.axvspan(0.2, 0.4, color="#ef8a62", alpha=0.16, linewidth=0)
    ax_hist.axvspan(0.4, 0.6, color="#d9d9d9", alpha=0.35, linewidth=0)
    ax_hist.axvspan(0.6, 0.8, color="#67a9cf", alpha=0.16, linewidth=0)
    ax_hist.axvspan(0.8, 1.0, color="#2166ac", alpha=0.16, linewidth=0)

    ax_hist.hist(
        final_opinions,
        bins=bins,
        color="white",
        edgecolor="black",
        linewidth=0.65
    )

    ax_hist.set_xlim(0, 1)
    ax_hist.set_xlabel("意见值", fontsize=10)
    ax_hist.set_ylabel("节点数量", fontsize=10)
    ax_hist.set_title("F0意见分布", fontsize=11)

    ax_hist.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_hist.tick_params(axis="both", labelsize=9)

    ax_hist.grid(
        axis="y",
        linestyle="--",
        linewidth=0.4,
        alpha=0.35
    )

    for spine in ["top", "right"]:
        ax_hist.spines[spine].set_visible(False)

    # 在横轴下方标明区间含义。
    interval_labels = [
        (0.10, "极端左侧\nx<0.2", "#b2182b"),
        (0.30, "强倾向左侧\n0.2≤x<0.4", "#ef8a62"),
        (0.50, "温和/中立\n0.4≤x≤0.6", "#737373"),
        (0.70, "强倾向右侧\n0.6<x≤0.8", "#67a9cf"),
        (0.90, "极端右侧\nx>0.8", "#2166ac"),
    ]

    for xpos, text, color in interval_labels:
        ax_hist.text(
            xpos,
            -0.18,
            text,
            transform=ax_hist.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.5,
            color=color
        )

    plt.subplots_adjust(
        left=0.12,
        right=0.98,
        top=0.90,
        bottom=0.30
    )

    hist_png_path = os.path.join(output_dir, f"{hist_save_name}.png")
    hist_svg_path = os.path.join(output_dir, f"{hist_save_name}.svg")

    plt.savefig(hist_png_path, dpi=600, bbox_inches="tight")
    plt.savefig(hist_svg_path, bbox_inches="tight")
    plt.show()

    print()
    print(f"F0意见分布图 PNG 已保存至: {hist_png_path}")
    print(f"F0意见分布图 SVG 已保存至: {hist_svg_path}")


# =========================================================
# 4. 主程序：分别输出小世界网络图与 F0 意见分布图
# =========================================================
if __name__ == "__main__":
    print("开始运行增强极化模型，生成 F0 双峰极化状态...")

    results = enhanced_polarization_model()

    (
        initial,
        final,
        polarization_hist,
        extreme_hist,
        moderate_hist,
        neutral_hist,
        interaction_count,
        stubborn_mask
    ) = results

    plot_ws_network_under_f0(
        final_opinions=final,
        k=10,
        p_rewire=0.1,
        seed=42,
        network_save_name="ws_network_under_F0_polarized_network",
        hist_save_name="F0_opinion_distribution",
        edge_sample_frac=0.30
    )