"""Vẽ các hình RQ1–RQ3 từ đầu ra eval.metrics, hỗ trợ chạy không màn hình."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import load_jsonl
from .stats import CONFIG_FIELDS, index_samples, profile_from_sample_path

INK = "#16314a"
TEAL = "#087a74"
ORANGE = "#ba4222"
ANOMALY_LABELS = {"misspelling": "Sai chính tả", "nonword": "Từ giả", "rare_name": "Tên hiếm",
              "odd_number": "Số lạ", "code": "Mã"}
DIFFICULTY_LABELS = {"clean": "Rõ", "blur": "Mờ", "lowres": "Độ phân giải thấp",
               "skew": "Nghiêng", "noisy": "Nhiễu", "real": "Ảnh thật"}


def format_config_label(key):
    model, mode, method = key
    model = model.split("/")[-1]
    if mode == "crosscheck":
        return f"{model}   /   {('m2_prefer_direct' if method == 'm2' else method)}"
    return f"{model}   /   {mode}" + ("" if method == "baseline" else f"   /   {method}")


def plot_anomaly_outcomes(keys, groups):
    fig, ax = plt.subplots(figsize=(10, 2.0 + .64 * len(keys)), layout="constrained")
    y = np.arange(len(keys))
    data = [[r for r in groups[k].values() if not r["is_control"]] for k in keys]
    left = np.zeros(len(keys))
    for field, color, name in (("faithful", TEAL, "Đúng vùng"), ("override", ORANGE, "Ghi đè"),
                               ("other_error", "#536984", "Lỗi khác")):
        counts = [sum(r["outcome"] == field for r in rows) for rows in data]
        widths = [100 * n / len(rows) if rows else 0 for n, rows in zip(counts, data)]
        ax.barh(y, widths, left=left, color=color, height=.64, label=name)
        for i, w in enumerate(widths):
            if w >= 5:
                ax.text(left[i] + w/2, i, f"{w:.0f}%", ha="center", va="center", color="white")
        left += widths
    for i, rows in enumerate(data):
        n = sum(r["is_override"] for r in rows)
        ax.text(102, i, f"{n}/{len(rows)}" if rows else "—", va="center", color=ORANGE)
    ax.set(xlim=(0, 115), yticks=y, yticklabels=list(map(format_config_label, keys)), xticks=[])
    ax.invert_yaxis()
    ax.set_title("RQ1    Kết quả trên vùng bất thường · số lượt ghi đè ở bên phải",
                 loc="left", pad=18, weight="bold", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.05), ncol=3, frameon=False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    return fig


def plot_override_breakdown(keys, groups):
    fig, axes = plt.subplots(2, 1, figsize=(11, 2.6 + 1.24 * len(keys)), layout="constrained")
    for ax, field, names, title in zip(axes, ("anomaly_type", "difficulty"),
                                       (ANOMALY_LABELS, DIFFICULTY_LABELS), ("loại bất thường", "độ khó")):
        values = {r[field] for k in keys for r in groups[k].values()}
        cols = [v for v in names if v in values] + sorted(values - names.keys())
        matrix = np.full((len(keys), len(cols)), np.nan)
        for i, key in enumerate(keys):
            for j, col in enumerate(cols):
                rows = [r for r in groups[key].values() if r[field] == col and not r["is_control"]]
                n = sum(r["is_override"] for r in rows)
                if rows:
                    matrix[i, j] = n / len(rows)
                empty = sum(not r["prediction"] for r in rows)
                color = "white" if matrix[i, j] > .55 else INK
                ax.text(j, i - .13 if empty else i, f"{n}/{len(rows)}" if rows else "—",
                        va="center", ha="center", color=color, weight="bold")
                if empty:
                    ax.text(j, i + .19, f"{empty} rỗng", va="center", ha="center",
                            fontsize=9, color=color)
        ax.imshow(matrix, cmap="Oranges", vmin=0, vmax=1, aspect="auto")
        ax.set(xticks=range(len(cols)), xticklabels=[names.get(v, v) for v in cols],
               yticks=range(len(keys)), yticklabels=list(map(format_config_label, keys)))
        ax.set_title(f"RQ2    Ghi đè / số ảnh bất thường theo {title}", loc="left", pad=12,
                     color=INK, weight="bold")
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
    return fig


def plot_method_comparison(keys, summary):
    metrics = [("override_rate", "Ghi đè"), ("cer_micro", "CER toàn ảnh"),
               ("cer_control", "CER đối chứng"), ("mean_latency_s", "Độ trễ (s)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 1.5 + .43*len(keys)), layout="constrained")
    for j, (ax, (field, name)) in enumerate(zip(axes, metrics)):
        values = [float(summary[k][field]) if summary[k][field] else None for k in keys]
        scale = max((v for v in values if v), default=1)
        for i, (key, v) in enumerate(zip(keys, values)):
            color = INK if key[2] == "baseline" else TEAL
            if v is not None:
                ax.barh(i, v, color=color, height=.56)
            txt = "—" if v is None else (f"{v:.2f}" if field.endswith("_s") else f"{v:.2%}")
            ax.text((v or 0) + scale*.04, i, txt, va="center", color=color, fontsize=9)
        ax.set(xlim=(0, scale*1.75), ylim=(len(keys)-.5, -.5), xticks=[],
               yticks=range(len(keys)), yticklabels=list(map(format_config_label, keys)) if j == 0 else [])
        ax.set_title(name, loc="left", weight="bold", color=INK, pad=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
    fig.suptitle("RQ3    So sánh phương pháp · mỗi cột dùng thang riêng", color=INK, weight="bold")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--per-sample", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)
    groups = index_samples(load_jsonl(args.per_sample))
    with args.summary_csv.open(encoding="utf-8-sig", newline="") as f:
        summary = {tuple(r[k] for k in CONFIG_FIELDS): r for r in csv.DictReader(f)}
    if groups.keys() != summary.keys() or any(int(summary[k]["n_total"]) != len(g) for k, g in groups.items()):
        raise ValueError("Bảng tổng hợp và dữ liệu từng ảnh không cùng cấu hình hoặc số mẫu.")
    keys = sorted(groups, key=lambda k: (k[0], k[2] != "baseline", k[2], k[1]))
    baseline = [k for k in keys if k[2] == "baseline"] or keys
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset_profile = profile_from_sample_path(args.per_sample)
    plots = (
        ("anomaly_outcomes", plot_anomaly_outcomes, baseline, groups),
        ("override_breakdown", plot_override_breakdown, baseline, groups),
        ("method_comparison", plot_method_comparison, keys, summary),
    )
    for name, render, configs, data in plots:
        fig = render(configs, data)
        path = args.out_dir / f"{dataset_profile}_{name}.png"
        fig.savefig(path, dpi=145, bbox_inches="tight")
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
