"""Lấy một tập con nhỏ, chia đều, từ metadata để chạy thử pipeline (mốc tuần 1).

    python data/subset.py data/generated/metadata.jsonl
    # -> data/generated/metadata_smoke20.jsonl

Mặc định 20 ảnh: với mỗi loại bất thường lấy 1 mẫu bất thường và mẫu đối chứng
sinh đôi của nó, mỗi mẫu ở 2 mức độ khó (clean, noisy) => 5 x 2 x 2 = 20.
Như vậy bản chạy thử có đủ: 5 loại, cặp bất thường/đối chứng, ảnh rõ và ảnh khó.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metadata")
    ap.add_argument("--pairs-per-type", type=int, default=1)
    ap.add_argument("--difficulties", default="clean,noisy")
    ap.add_argument("--out", help="mặc định: metadata_smoke<N>.jsonl cạnh file metadata")
    a = ap.parse_args()

    meta = Path(a.metadata)
    rows = [json.loads(l) for l in meta.read_text(encoding="utf-8").splitlines() if l.strip()]
    diffs = [d.strip() for d in a.difficulties.split(",") if d.strip()]

    controls = sorted({r["base_id"] for r in rows if r["is_control"]})
    pair_of = {r["base_id"]: r["pair_id"] for r in rows if r["is_control"]}
    chosen, per_type = [], {}
    for cb in controls:
        t = next(r["anomaly_type"] for r in rows if r["base_id"] == cb)
        if per_type.get(t, 0) >= a.pairs_per_type:
            continue
        per_type[t] = per_type.get(t, 0) + 1
        chosen += [pair_of[cb], cb]
    keep = set(chosen)
    sub = [r for r in rows if r["base_id"] in keep and r["difficulty"] in diffs]
    out = Path(a.out) if a.out else meta.with_name(f"metadata_smoke{len(sub)}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for r in sub:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Đã ghi {len(sub)} dòng vào {out}")


if __name__ == "__main__":
    main()
