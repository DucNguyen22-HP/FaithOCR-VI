"""Regenerate the paper's tables and vector plot from the repository's saved predictions."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "results" / "tables").is_dir())
DATA = ROOT / "results" / "tables"
MODELS = {"Qwen/Qwen3.5-4B": "Qwen", "baidu/Qianfan-OCR": "Qianfan"}
BASE = "nothink", "baseline"
THINK = "think", "baseline"
M1 = "nothink", "m1_verbatim_vi"
METHODS = {
    BASE: "Trực tiếp", THINK: "Suy luận", M1: "M1 trực tiếp",
    ("think", M1[1]): "M1 suy luận",
    ("crosscheck", "m2"): "M2 trực tiếp",
    ("crosscheck", "m2_char_guard"): "M2 ký tự",
    ("crosscheck", "m2_anti_override"): "M2 cục bộ",
    ("crosscheck", "m2_prefer_think"): "M2 suy luận",
    ("nothink", "m3_vcd_diffusion_noise"): "M3 nhiễu",
    ("nothink", "m3_vcd_glyph_blur"): "M3 mờ",
    ("nothink", "m3_vcd_blank"): "M3 đồng màu",
}
output = []


def csv_rows(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fmt(x, factor=100, precision=2):
    return f"{factor * float(x):.{precision}f}".replace(".", ",")


def row(*fields):
    return " & ".join(map(str, fields)) + r" \\"


def table(name, body):
    output.extend([r"\newcommand{" + chr(92) + name + "}{%", *body, "}"])


def read(profile, size):
    groups = defaultdict(dict)
    with (DATA / (profile + "_all_methods_per_sample.jsonl")).open(encoding="utf8") as f:
        for r in map(json.loads, f):
            group = groups[r["model"], r["mode"], r["method"]]
            assert r["id"] not in group
            group[r["id"]] = r
    summary = {}
    for s in csv_rows(profile + "_all_methods_summary"):
        key = s["model"], s["mode"], s["method"]
        sample = groups[key]
        rows = list(sample.values())
        assert len(rows) == size == int(s["n_total"])
        for k in ("override", "faithful", "other_error", "control"):
            assert sum(r["is_" + k] for r in rows) == int(s["n_" + k])
        assert sum(not r["prediction"] for r in rows) == int(s["n_empty"])
        for k, field in (("cer_micro", "char"), ("wer_micro", "word"), ("cer_control", "char")):
            sub = [r for r in rows if k != "cer_control" or r["is_control"]]
            rate = sum(r[field + "_distance"] for r in sub) / sum(r[field + "_ref_len"] for r in sub)
            assert abs(rate - float(s[k])) < 1e-9
        assert abs(sum(r["latency_s"] for r in rows) / size - float(s["mean_latency_s"])) < 1e-5
        summary[key] = s
    assert set(groups) == set(summary)
    assert all(set(g) == set(next(iter(groups.values()))) for g in groups.values())
    print(profile, len(groups), "configurations checked,", size, "images per configuration")
    return groups, summary


def main_tables(groups, full, real):
    comparisons, costs, photos, transitions = [], [], [], []
    for mod, label in MODELS.items():
        if comparisons:
            comparisons.append(r"\midrule")
            costs.append(r"\midrule")
            photos.append(r"\midrule")
        for index, (method, name) in enumerate(METHODS.items()):
            r = full[mod, *method]
            if index in (2, 4, 8):
                comparisons.append(r"\addlinespace[2pt]")
            comparisons.append(row(label if not index else "", name, r["n_override"],
                                   *[fmt(r[k]) for k in ("override_rate", "faithful_rate")], r["n_empty"],
                                   *[fmt(r[k]) for k in ("cer_micro", "wer_micro", "cer_control")],
                                   fmt(r["mean_latency_s"], 1)))
            if method in (BASE, THINK):
                costs.append(row(label if not index else "", name, fmt(r["cer_anomaly_span"]),
                                 fmt(r["wer_anomaly_span"]), r["tone_errors"], r["modifier_errors"],
                                 fmt(r["char_insertion_rate"], 100, 3), fmt(r["mean_num_tokens"], 1)))
            if method in (BASE, THINK, M1) or name in ("M2 cục bộ", "M3 đồng màu"):
                a = real[mod, *method]
                photos.append(row(label if not index else "", name, a["n_override"],
                                  a["n_faithful"], a["n_empty"], fmt(a["cer_micro"]), fmt(a["cer_control"])))
        d = groups[mod, *BASE]
        for method in (BASE, THINK, M1):
            s = groups[mod, *method]
            pairs = [(s[c["pair_id"] + "-" + c["difficulty"]], c) for c in s.values() if c["is_control"]]
            assert all(x["plausible"] == y["gt"] for x, y in pairs) and len(pairs) == 250
            repeated = Counter(r["base_id"] for r in s.values() if r["is_override"])
            print(label, method, "paired outputs identical to control GT",
                  sum(x["prediction"] == y["prediction"] == y["gt"] for x, y in pairs),
                  "overrides in all five conditions", sum(n == 5 for n in repeated.values()))
            if method == BASE:
                continue
            outcomes = ("override", "faithful", "other_error")
            counts = Counter((r["outcome"], s[i]["outcome"] if s[i]["prediction"] else "empty")
                             for i, r in d.items() if not r["is_control"])
            if label == "Qwen":
                if transitions:
                    transitions.append(r"\midrule")
                for j, (before, title) in enumerate(zip(outcomes, ("Ghi đè", "Đúng", "Khác"))):
                    cells = [counts[before, after] for after in (*outcomes, "empty")]
                    transitions.append(row(("Suy luận" if method == THINK else "M1") if not j else "",
                                           title, *cells, sum(cells)))
            if method == THINK:
                answered = [i for i in d if s[i]["prediction"]]
                print(label, "missing", size_empty(s), "edits from missing",
                      sum(r["char_distance"] for r in s.values() if not r["prediction"]))
                for group in (d, s):
                    print("Matched nonempty subset", len(answered),
                          *(sum(group[i][k] for i in answered)
                            for k in ("is_override", "is_faithful", "char_distance", "char_ref_len")))
    table("AllMethods", comparisons)
    table("CostRows", costs)
    table("PhotoRows", photos)
    table("TransitionRows", transitions)


def size_empty(group):
    return dict(Counter(r["num_tokens"] for r in group.values() if not r["prediction"]))


def intervals():
    """Use paired bootstrap estimates, not differences of marginal intervals."""
    by_pair = {(r["model"], r["mode_b"], r["method_b"]): r
               for r in csv_rows("full1000_paired_tests") if (r["mode_a"], r["method_a"]) == BASE}
    body = []
    for mod, label in MODELS.items():
        if body:
            body.append(r"\midrule")
        for i, method in enumerate((THINK, M1, ("crosscheck", "m2_anti_override"),
                                    ("crosscheck", "m2_prefer_think"),
                                    ("nothink", "m3_vcd_diffusion_noise"),
                                    ("nothink", "m3_vcd_glyph_blur"), ("nothink", "m3_vcd_blank"))):
            s = by_pair[mod, *method]
            assert int(s["n_pairs"]) == 1000 and not int(s["n_left_only"]) + int(s["n_right_only"])
            cells = []
            for metric in ("override_rate", "cer_micro", "cer_control"):
                mid, lo, hi = (fmt(s[k + "_" + metric]).replace("-", "−") for k in ("delta", "lo", "hi"))
                cells.extend((mid, f"[{lo} đến {hi}]"))
            body.append(row(label if not i else "", METHODS[method], *cells))
    table("IntervalRows", body)


def selective():
    body = []
    for mod, label in MODELS.items():
        if body:
            body.append(r"\midrule")
        for i, s in enumerate(r for r in csv_rows("full1000_m2_selective_summary") if r["model"] == mod):
            gate = "Hai lượt" if s["gate_mode"] == "dual_fast" else "Từ điển"
            rule = "Cục bộ" if s["strategy"] == "anti_override" else "Suy luận"
            body.append(row(label if not i else "", gate, rule, s["n_think_called"],
                            *[fmt(s[k]) for k in ("override_rate", "faithful_rate", "cer_micro", "cer_control")],
                            fmt(s["mean_latency_s"], 1), fmt(s["latency_saved_pct"], 1).replace("-", "−")))
    table("SelectiveRows", body)


def taxonomy():
    """Emit symmetric 14-row error taxonomy table from full1000_error_taxonomy.csv."""
    tax = {(r["model"], r["mode"], r["method"]): r
           for r in csv_rows("full1000_error_taxonomy")}
    order = (
        BASE,
        THINK,
        M1,
        ("think", M1[1]),
        ("nothink", "m3_vcd_diffusion_noise"),
        ("nothink", "m3_vcd_glyph_blur"),
        ("nothink", "m3_vcd_blank"),
    )
    fields = (
        "n_exact_match",
        "n_empty_truncated",
        "n_override",
        "n_soft_linewrap_only",
        "n_formatting_only",
        "n_diacritic_only",
        "n_foreign_or_hallucination",
        "n_visual_glyph",
    )
    body = []
    for mod, label in MODELS.items():
        if body:
            body.append(r"\midrule")
        for idx, method in enumerate(order):
            r = tax[mod, *method]
            assert sum(int(r[k]) for k in fields) == 1000
            if idx in (2, 4):
                body.append(r"\addlinespace[2pt]")
            body.append(row(label if not idx else "", METHODS[method],
                            *[r[k] for k in fields], r["dong_to_symbol_chars"]))
    table("TaxonomyRows", body)


def plot():
    data = {(r["model"], r["mode"], r["group_value"]): r
            for r in csv_rows("full1000_rq2_bootstrap")
            if r["method"] == "baseline" and r["metric"] == "override_rate"}
    keys = ["misspelling", "rare_name", "nonword", "odd_number", "code",
            "clean", "blur", "lowres", "skew", "noisy"]
    names = ["Sai chính tả", "Tên hiếm", "Từ giả", "Số bất thường", "Mã và URL",
             "Rõ", "Mờ", "Độ phân giải thấp", "Nghiêng", "Nhiễu"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "text.color": "#172531", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.spines.bottom": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.30, 3.43), sharey=True)
    fig.subplots_adjust(left=.178, right=.982, top=.89, bottom=.155, wspace=.12)
    series = [("nothink", "Trực tiếp", "#0C5965", "o"), ("think", "Suy luận", "#B44918", "s")]
    ypos = [i if i < 5 else i + .55 for i in range(10)]
    for ax, (model, label) in zip(axes, MODELS.items()):
        ax.set_title(label, weight="bold", fontsize=9, pad=5)
        ax.set_xlim(-1.7, 80)
        ax.set_ylim(10.10, -.56)
        ax.set_yticks(ypos, names)
        ax.set_xticks([0, 20, 40, 60, 80], ["0", "20", "40", "60", "80%"])
        ax.tick_params(length=0, pad=3, labelsize=7.6)
        ax.axhline(4.78, color="#9CAEB2", lw=.65)
        ax.grid(axis="x", color="#CDD7DA", linewidth=.55)
        for j, (mode, _, color, marker) in enumerate(series):
            for y, key in zip(ypos, keys):
                r = data[model, mode, key]
                assert r["n_anomaly"] == "150" and r["repeats"] == "2000"
                lo, mid, hi = [100 * float(r[k]) for k in ("ci_low", "estimate", "ci_high")]
                ax.errorbar(mid, y + (j-.5)*.34, xerr=[[mid-lo], [hi-mid]], capsize=1.45,
                            color=color, elinewidth=1, marker=marker, markersize=3.6, markeredgewidth=.65,
                            markerfacecolor="white" if j else color, zorder=3)
    fig.legend(handles=[Line2D([0], [0], color=c, marker=m, label=l, linewidth=1.0,
                               markersize=4.5, markerfacecolor="white" if j else c)
                        for j, (_, l, c, m) in enumerate(series)], loc="lower center",
               frameon=False, ncol=2, borderaxespad=.2)
    fig.savefig(HERE / "figures" / "override.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    rows, full = read("full1000", 1000)
    real_rows, real = read("real40", 40)
    manual = csv_rows("manual_error_review_100")
    assert len(manual) == len({r["id"] for r in manual}) == 120
    print("Manual labels", Counter(r["loai_loi_xac_nhan"] for r in manual))
    ref = next(iter(rows.values()))
    print("Repeated text on photographed cards", sum(
        r["gt"] in {v["gt"] for v in ref.values()} for r in next(iter(real_rows.values())).values()))
    main_tables(rows, full, real)
    intervals()
    selective()
    taxonomy()
    plot()
    (HERE / "tables.tex").write_text("\n".join(output) + "\n", encoding="utf8")

