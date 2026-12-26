"""Khoảng tin cậy theo cụm văn bản và kiểm định cặp cho FaithOCR-VI."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

from .metrics import load_jsonl, write_summary_csv

CONFIG_FIELDS = ("model", "mode", "method")
BOOTSTRAP_METRICS = ("override_rate", "cer_micro", "wer_micro", "cer_control", "wer_control")
RQ2_GROUP_FIELDS = ("anomaly_type", "difficulty")
_CANONICAL_RQ2_ORDER = {
    "anomaly_type": ("misspelling", "nonword", "rare_name", "odd_number", "code"),
    "difficulty": ("clean", "blur", "lowres", "skew", "noisy", "real"),
}


def profile_from_sample_path(path: Path) -> str:
    return path.stem.removesuffix("_per_sample").removesuffix("_all_methods")


def index_samples(rows):
    """Mỗi cấu hình chỉ có một dự đoán cho mỗi ảnh."""
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in CONFIG_FIELDS)
        sample_id = row["id"]
        if sample_id in groups[key]:
            raise ValueError(f"Trùng id {sample_id} trong {key}")
        groups[key][sample_id] = row
    if not groups:
        raise ValueError("Không có mẫu để phân tích.")
    return groups


def iter_comparison_pairs(groups):
    """RQ1 trong cùng prompt. RQ3 so với baseline cùng mode, M2 so với cả hai."""
    for key in sorted(groups):
        model, mode, method = key
        if mode == "think" and (model, "nothink", method) in groups:
            yield (model, "nothink", method), key
        if method == "baseline":
            continue
        modes = ("nothink", "think") if mode == "crosscheck" else (mode,)
        for ref_mode in modes:
            ref = (model, ref_mode, "baseline")
            if ref in groups:
                yield ref, key


def _cluster_id(row):
    return row.get("base_id") or row["id"]


def _metric_counts_by_cluster(rows, metric):
    """Tử và mẫu số cộng được trong từng cụm. Loại nhóm không thuộc chỉ số."""
    counts = defaultdict(lambda: [0, 0])
    for r in rows:
        if metric == "override_rate":
            if r["is_control"]:
                continue
            num, den = int(r["is_override"]), 1
        else:
            if metric.endswith("_control") and not r["is_control"]:
                continue
            field = "char" if metric.startswith("cer") else "word"
            num, den = r[field + "_distance"], r[field + "_ref_len"]
        pair = counts[_cluster_id(r)]
        pair[0] += num
        pair[1] += den
    return np.asarray([counts[k] for k in sorted(counts)], dtype=float).reshape(-1, 2)


def bootstrap(rows, metric, *, other=None, repeats=2000, seed=2026):
    """CI percentile cho tỉ lệ micro hoặc chênh lệch (other - rows) trên cùng cụm."""
    counts = _metric_counts_by_cluster(rows, metric)
    if other is not None:
        target = _metric_counts_by_cluster(other, metric)
        if not np.array_equal(counts[:, 1], target[:, 1]):
            raise ValueError("Hai cấu hình không cùng mẫu số theo cụm.")
        counts[:, 0] = target[:, 0] - counts[:, 0]
    n = len(counts)
    if not n or not counts[:, 1].sum():
        return None, None, None, n
    estimate = counts[:, 0].sum() / counts[:, 1].sum()
    if n == 1:
        return estimate, None, None, n
    rng = np.random.default_rng(seed)
    draws = rng.integers(n, size=(repeats, n))
    totals = counts[draws].sum(axis=1)
    valid = totals[totals[:, 1] > 0]
    ci_low, ci_high = np.quantile(valid[:, 0] / valid[:, 1], [0.025, 0.975])
    return estimate, ci_low, ci_high, n


def paired_tests(left, right, *, repeats=2000, seed=2026):
    paired_ids = sorted(left.keys() & right.keys())
    reference = [left[sample_id] for sample_id in paired_ids]
    candidate = [right[sample_id] for sample_id in paired_ids]
    overrides_removed = overrides_added = 0
    cer_deltas_by_cluster = defaultdict(list)
    cluster_ov_a, cluster_ov_b = defaultdict(int), defaultdict(int)
    for before, after in zip(reference, candidate):
        cluster_id = _cluster_id(before)
        if (cluster_id != _cluster_id(after) or before["is_control"] != after["is_control"]
                or before["gt"] != after["gt"]):
            raise ValueError(f"Nhãn khác nhau cho id {before['id']}")
        if not before["is_control"]:
            overrides_removed += int(before["is_override"] and not after["is_override"])
            overrides_added += int(after["is_override"] and not before["is_override"])
            cluster_ov_a[cluster_id] += int(before["is_override"])
            cluster_ov_b[cluster_id] += int(after["is_override"])
        cer_deltas_by_cluster[cluster_id].append(after["cer"] - before["cer"])

    result = dict(
        n_pairs=len(paired_ids),
        n_left_only=len(left) - len(paired_ids),
        n_right_only=len(right) - len(paired_ids),
        n_base=len(cer_deltas_by_cluster),
        n_anomaly=sum(not row["is_control"] for row in reference),
        override_removed=overrides_removed,
        override_added=overrides_added,
    )
    for metric in BOOTSTRAP_METRICS:
        delta, ci_low, ci_high, _ = bootstrap(
            reference, metric, other=candidate, repeats=repeats, seed=seed
        )
        result["delta_" + metric] = delta
        result["lo_" + metric] = ci_low
        result["hi_" + metric] = ci_high

    # McNemar exact hai phía trên các cặp ảnh bất đồng.
    discordant_pairs = overrides_removed + overrides_added
    mcnemar_p = binomtest(overrides_removed, discordant_pairs).pvalue if discordant_pairs else 1.0
    result["mcnemar_p"] = mcnemar_p if result["n_anomaly"] else None
    # Kiểm định dấu hai phía ở mức cụm văn bản gốc (base_id) để tránh nhân cỡ mẫu.
    cl_improved = sum(1 for k in cluster_ov_a if cluster_ov_b[k] < cluster_ov_a[k])
    cl_worsened = sum(1 for k in cluster_ov_a if cluster_ov_b[k] > cluster_ov_a[k])
    cl_disc = cl_improved + cl_worsened
    result["cluster_override_improved"] = cl_improved
    result["cluster_override_worsened"] = cl_worsened
    result["cluster_sign_p"] = (
        float(binomtest(cl_improved, cl_disc).pvalue)
        if cl_disc
        else (1.0 if result["n_anomaly"] else None)
    )
    # Wilcoxon trên chênh lệch CER trung bình mỗi base, tránh nhân số quan sát.
    mean_deltas = np.round([np.mean(deltas) for deltas in cer_deltas_by_cluster.values()], 12)
    result["wilcoxon_cer_p"] = (
        float(wilcoxon(mean_deltas).pvalue) if np.any(mean_deltas) else (1.0 if paired_ids else None)
    )
    return result


def _ordered_group_values(values, group_field):
    canonical = _CANONICAL_RQ2_ORDER.get(group_field, ())
    known = [v for v in canonical if v in values]
    extra = sorted(v for v in values if v not in canonical)
    return known + extra


def analyze_rq2(rows, *, repeats=2000, seed=2026):
    """Khoảng tin cậy bootstrap 95% theo cụm `base_id` cho từng `anomaly_type` và `difficulty` (RQ2)."""
    groups = index_samples(rows)
    rq2_intervals = []
    for key, samples in sorted(groups.items()):
        sample_list = list(samples.values())
        for group_field in RQ2_GROUP_FIELDS:
            present = {
                str(r[group_field])
                for r in sample_list
                if r.get(group_field) is not None and str(r[group_field]) != ""
            }
            for group_value in _ordered_group_values(present, group_field):
                sub_rows = [r for r in sample_list if str(r.get(group_field)) == group_value]
                n_total = len(sub_rows)
                n_anomaly = sum(not r["is_control"] for r in sub_rows)
                n_control = n_total - n_anomaly
                n_override = sum(bool(r["is_override"]) for r in sub_rows if not r["is_control"])
                for metric in BOOTSTRAP_METRICS:
                    estimate, ci_low, ci_high, n_base = bootstrap(
                        sub_rows, metric, repeats=repeats, seed=seed
                    )
                    rq2_intervals.append(
                        dict(
                            zip(CONFIG_FIELDS, key),
                            group_by=group_field,
                            group_value=group_value,
                            metric=metric,
                            n_total=n_total,
                            n_anomaly=n_anomaly,
                            n_control=n_control,
                            n_override=n_override,
                            n_base=n_base,
                            estimate=estimate,
                            ci_low=ci_low,
                            ci_high=ci_high,
                            repeats=repeats,
                            seed=seed,
                        )
                    )
    return rq2_intervals


def analyze(rows, *, repeats=2000, seed=2026):
    groups = index_samples(rows)
    intervals, tests = [], []
    for key, samples in sorted(groups.items()):
        for metric in BOOTSTRAP_METRICS:
            estimate, ci_low, ci_high, n = bootstrap(samples.values(), metric, repeats=repeats, seed=seed)
            intervals.append(dict(zip(CONFIG_FIELDS, key), metric=metric, n_base=n, estimate=estimate,
                                  ci_low=ci_low, ci_high=ci_high, repeats=repeats, seed=seed))
    for left, right in iter_comparison_pairs(groups):
        pair = paired_tests(groups[left], groups[right], repeats=repeats, seed=seed)
        tests.append(dict(model=left[0], mode_a=left[1], method_a=left[2],
                          mode_b=right[1], method_b=right[2], **pair))
    return intervals, tests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-sample", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats phải dương")
    rows = load_jsonl(args.per_sample)
    intervals, tests = analyze(rows, repeats=args.repeats, seed=args.seed)
    rq2_intervals = analyze_rq2(rows, repeats=args.repeats, seed=args.seed)
    dataset_profile = profile_from_sample_path(args.per_sample)
    for name, table in (
        ("bootstrap", intervals),
        ("rq2_bootstrap", rq2_intervals),
        ("paired_tests", tests),
    ):
        print(write_summary_csv(table, args.out_dir / f"{dataset_profile}_{name}.csv"))


if __name__ == "__main__":
    main()
