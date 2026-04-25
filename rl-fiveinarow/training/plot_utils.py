"""
训练指标落盘与绘图工具
"""
import json
import os
from typing import Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_json(path: str, payload):
    """保存 JSON 指标文件。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_metric_curves(
    run_dir: str,
    stem: str,
    points: List[dict],
    title: str,
    x_key: str,
    groups: Sequence[Tuple[str, Sequence[Tuple[str, str]]]],
):
    """
    保存指标点 JSON 和曲线图。

    Args:
        run_dir: 输出目录
        stem: 文件名前缀
        points: 指标点列表
        title: 图标题
        x_key: 横轴字段名
        groups: [(subplot_title, [(metric_key, label), ...]), ...]
    """
    os.makedirs(run_dir, exist_ok=True)
    save_json(os.path.join(run_dir, f"{stem}.json"), points)

    if not points:
        return

    valid_groups = []
    for subplot_title, series in groups:
        present_series = []
        for metric_key, label in series:
            if any(point.get(metric_key) is not None for point in points):
                present_series.append((metric_key, label))
        if present_series:
            valid_groups.append((subplot_title, present_series))

    if not valid_groups:
        return

    fig, axes = plt.subplots(len(valid_groups), 1, figsize=(10, 4 * len(valid_groups)))
    if len(valid_groups) == 1:
        axes = [axes]

    x_values = [point[x_key] for point in points]
    for ax, (subplot_title, series) in zip(axes, valid_groups):
        for metric_key, label in series:
            y_values = [point.get(metric_key) for point in points]
            ax.plot(x_values, y_values, marker="o", linewidth=1.8, markersize=3, label=label)
        ax.set_title(subplot_title)
        ax.set_xlabel(x_key)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, f"{stem}.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
