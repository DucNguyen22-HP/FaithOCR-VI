"""Supplementary paired analysis, run from the repository with Python 3.11+."""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "results" / "tables").is_dir())
sys.path.insert(0, str(ROOT))
from eval.metrics import evaluate_predictions, load_jsonl
from eval.stats import paired_tests
from methods.crosscheck import selective_crosscheck_rows

tables = ROOT / "results" / "tables"
raw = ROOT / "results" / "raw"
meta = load_jsonl(ROOT / "data/generated/full1000/metadata.jsonl")
with (tables / "full1000_all_methods_per_sample.jsonl").open(encoding="utf8") as handle:
    m1 = {r["id"]: r for r in map(json.loads, handle) if
          r["model"] == "Qwen/Qwen3.5-4B" and r["method"] == "m1_verbatim_vi" and r["mode"] == "nothink"}
with (tables / "full1000_m2_selective_summary.csv").open(encoding="utf8", newline="") as handle:
    ref = next(r for r in csv.DictReader(handle) if r["model"] == "Qwen/Qwen3.5-4B"
               and r["gate_mode"] == "dual_fast" and r["strategy"] == "anti_override")
pred, diag = selective_crosscheck_rows(
    load_jsonl(raw / "qwen35_baseline_nothink_full1000.jsonl"),
    load_jsonl(raw / "qwen35_baseline_think_full1000.jsonl"),
    secondary_direct_rows=load_jsonl(raw / "qwen35_m1_verbatim_vi_nothink_full1000.jsonl"),
    gate_mode="dual_fast", strategy="anti_override")
evaluated, warnings = evaluate_predictions(meta, [p.to_contract_dict() for p in pred], strict_ids=True)
cand = {r.id: r.to_dict() for r in evaluated}
assert not warnings and len(cand) == len(m1) == 1000
assert diag["n_think_called"] == int(ref["n_think_called"])
assert abs(diag["mean_latency_s"] - float(ref["mean_latency_s"])) < .0001
assert abs(sum(r["is_override"] for r in cand.values()) / 750 - float(ref["override_rate"])) < 1e-6
assert abs(sum(r["char_distance"] for r in cand.values()) / sum(r["char_ref_len"] for r in cand.values())
           - float(ref["cer_micro"])) < 1e-6
result = paired_tests(m1, cand, repeats=2000, seed=2026)
print("Character edits, M1 vs. M2-Selective:", *(sum(r["char_distance"] for r in g.values()) for g in (m1, cand)))
print("Paired estimates, M2-Selective minus M1")
print(json.dumps(result, indent=2))

