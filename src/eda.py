# -*- coding: utf-8 -*-
"""
数据集探索性分析（EDA）：
1. 统计各类别样本数量，绘制类别分布柱状图
2. 每类随机抽取 5 张图片，绘制样本展示拼图
运行：python eda.py
输出：results/class_distribution.png、results/sample_grid.png
"""
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import DATA_DIR, RESULT_DIR, CLASS_NAMES_CN

# Windows 中文字体，避免图表中文乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    classes = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())

    counts, samples = {}, {}
    random.seed(42)
    for c in classes:
        files = [
            f for f in (DATA_DIR / c).iterdir()
            if f.is_file() and f.suffix.lower() in IMG_EXTS
        ]
        counts[c] = len(files)
        samples[c] = random.sample(files, min(5, len(files)))

    # 1. 类别分布柱状图
    total_n = sum(counts.values())
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    labels = [f"{CLASS_NAMES_CN.get(c, c)}\n{c}" for c in classes]
    bars = ax.bar(labels, [counts[c] for c in classes], color="#4C9F70", width=0.6)
    ax.set_ylabel("样本数量（张）")
    ax.set_title(f"垃圾分类数据集类别分布（共 {total_n} 张，{len(classes)} 类）")
    ax.set_ylim(0, max(counts.values()) * 1.15)
    for bar, c in zip(bars, classes):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
            str(counts[c]), ha="center", va="bottom", fontsize=10,
        )
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # 2. 每类样本拼图（用 fig.text 在每行左侧标注类别，避免 ylabel 被裁剪）
    n_col = 5
    fig, axes = plt.subplots(len(classes), n_col, figsize=(n_col * 2.3, len(classes) * 2.5))
    for i, c in enumerate(classes):
        for j in range(n_col):
            ax = axes[i][j]
            if j < len(samples[c]):
                ax.imshow(Image.open(samples[c][j]).convert("RGB"))
            ax.axis("off")
    fig.subplots_adjust(
        left=0.105, right=0.99, top=0.95, bottom=0.01, hspace=0.10, wspace=0.05,
    )
    fig.suptitle("各类别样本示例", fontsize=14, y=0.985)
    fig.canvas.draw()  # 先渲染，拿到每行子图的实际位置用于对齐标签
    for i, c in enumerate(classes):
        pos = axes[i][0].get_position()
        y_center = (pos.y0 + pos.y1) / 2
        fig.text(
            0.012, y_center, f"{CLASS_NAMES_CN.get(c, c)}\n{c}",
            ha="left", va="center", fontsize=11,
        )
    plt.savefig(RESULT_DIR / "sample_grid.png", dpi=150)
    plt.close()

    print("各类别数量：", counts)
    print("已生成：", RESULT_DIR / "class_distribution.png")
    print("已生成：", RESULT_DIR / "sample_grid.png")


if __name__ == "__main__":
    main()
