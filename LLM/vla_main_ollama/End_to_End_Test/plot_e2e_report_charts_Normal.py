"""
从 E2E 测试报告文本中解析 MediaPipe / 大脑(LLM) 耗时，并生成柱状图（中、英两套文件名与文案）。
单样本总耗时 = MediaPipe(秒) + 大脑(秒)（报告内未记录小脑推理耗时，故未计入）。
"""
from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt

RE_SAMPLE_HEADER = re.compile(r"^---\s*样本\s+(\d+):\s*([^\s|]+)")
RE_MP = re.compile(r"MediaPipe 处理\s+(\d+)\s+帧图像耗时:\s*([\d.]+)\s*s")
RE_BRAIN = re.compile(r"大脑决策:.*?耗时\s*([\d.]+)\s*ms", re.DOTALL)

# 中文图：优先中文字体；英文图：优先西文字体（标题/轴为英文）
FONT_ZH = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
FONT_EN = ["DejaVu Sans", "Arial", "Helvetica", "Microsoft YaHei"]

CHART_SPECS: list[dict] = [
    {
        "suffix": "mediapipe",
        "color": "#2ecc71",
        "zh": (
            "MediaPipe 处理图像耗时（按样本）",
            "耗时 (s)",
        ),
        "en": (
            "MediaPipe processing time per sample",
            "Time (s)",
        ),
        "values_key": "mp",
    },
    {
        "suffix": "brain_llm",
        "color": "#3498db",
        "zh": (
            "大脑决策 (LLM) 耗时（按样本）",
            "耗时 (ms)",
        ),
        "en": (
            "Brain / LLM decision latency per sample",
            "Time (ms)",
        ),
        "values_key": "brain",
    },
    {
        "suffix": "sample_total",
        "color": "#9b59b6",
        "zh": (
            "单样本总耗时：MediaPipe + 大脑（报告内可解析项）",
            "耗时 (s)",
        ),
        "en": (
            "Per-sample total: MediaPipe + LLM (parsed from report)",
            "Time (s)",
        ),
        "values_key": "total",
    },
]


@dataclass
class SampleTiming:
    index: int
    episode: str
    mp_seconds: float
    brain_ms: float

    @property
    def total_seconds(self) -> float:
        return self.mp_seconds + self.brain_ms / 1000.0


def parse_report(path: str) -> list[SampleTiming]:
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    samples: list[SampleTiming] = []
    cur_idx: int | None = None
    cur_ep: str | None = None
    mp_s: float | None = None
    brain_ms: float | None = None

    def flush():
        nonlocal cur_idx, cur_ep, mp_s, brain_ms
        if cur_idx is not None and mp_s is not None and brain_ms is not None:
            samples.append(
                SampleTiming(
                    index=cur_idx,
                    episode=cur_ep or "?",
                    mp_seconds=mp_s,
                    brain_ms=brain_ms,
                )
            )
        mp_s, brain_ms = None, None

    for line in lines:
        m_h = RE_SAMPLE_HEADER.match(line.strip())
        if m_h:
            flush()
            cur_idx = int(m_h.group(1))
            cur_ep = m_h.group(2).strip()
            continue
        m_mp = RE_MP.search(line)
        if m_mp:
            mp_s = float(m_mp.group(2))
            continue
        m_b = RE_BRAIN.search(line)
        if m_b:
            brain_ms = float(m_b.group(1))
            continue
    flush()
    samples.sort(key=lambda s: s.index)
    return samples


def _apply_font_for_locale(lang: str):
    if lang == "zh":
        matplotlib.rcParams["font.sans-serif"] = FONT_ZH
    else:
        matplotlib.rcParams["font.sans-serif"] = FONT_EN
    matplotlib.rcParams["axes.unicode_minus"] = False


def _bar_chart(
    out_path: str,
    title: str,
    y_label: str,
    labels: list[str],
    values: list[float],
    color: str,
):
    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
    x = range(len(labels))
    ax.bar(x, values, color=color, edgecolor="black", linewidth=0.4)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="从 E2E 报告生成耗时图表（中英文各一套）")
    parser.add_argument(
        "--report",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "E2E_pipeline_report_1.txt",
        ),
        help="报告 txt 路径",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "chart", "Normal"
        ),
        help="图片输出目录（默认：End_to_End_Test/chart/Normal）",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    timings = parse_report(args.report)
    if not timings:
        raise SystemExit(f"未从报告中解析到任何样本耗时: {args.report}")

    labels = [f"{t.index}\n{t.episode}" for t in timings]
    value_lists = {
        "mp": [t.mp_seconds for t in timings],
        "brain": [t.brain_ms for t in timings],
        "total": [t.total_seconds for t in timings],
    }

    base = os.path.splitext(os.path.basename(args.report))[0]
    written: list[str] = []

    for lang in ("zh", "en"):
        _apply_font_for_locale(lang)
        for spec in CHART_SPECS:
            title, y_label = spec[lang]
            suffix = spec["suffix"]
            out_path = os.path.join(args.out_dir, f"{base}_{suffix}_{lang}.png")
            _bar_chart(
                out_path,
                title,
                y_label,
                labels,
                value_lists[spec["values_key"]],
                spec["color"],
            )
            written.append(out_path)

    print(f"已解析 {len(timings)} 个样本，共生成 {len(written)} 张图（zh/en × 3）-> {args.out_dir}")


if __name__ == "__main__":
    main()
