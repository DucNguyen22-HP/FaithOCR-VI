"""Pipeline điều phối đầu–cuối cho dự án FaithOCR-VI (Task D).

Kết nối tuần tự toàn bộ các mô-đun trong repo theo hợp đồng JSONL:
  1. `data`  : tải tài nguyên (nếu thiếu) -> sinh ảnh (`data/generate.py`) -> kiểm định (`data/validate.py`)
               -> trích tập `smoke20` (`data/subset.py`).
  2. `infer` : chạy suy luận vLLM (`models/runners.py`) cho `baidu/Qianfan-OCR` và `Qwen/Qwen3.5-4B`
               ở cả hai chế độ `nothink` / `think` trên prompt `baseline` và các biến thể `M1`.
  3. `m2`    : chạy kiểm tra chéo (`methods/crosscheck.py`) giữa các cặp `nothink` và `think`
               (hỗ trợ ablation nhiều chiến lược trọng tài cho RQ3).
  4. `m3`    : (tùy chọn, bật qua `--with-m3`) chạy giải mã tương phản theo ảnh (`methods/vcd.py`).
  5. `eval`  : chấm điểm NFC, CER/WER, tỉ lệ ghi đè (`eval/metrics.py`) và tự động gọi thêm
               `eval/stats.py`, `eval/plots.py` khi các mô-đun thống kê/biểu đồ có mặt.

Ví dụ sử dụng:
    # Xem trước toàn bộ chuỗi lệnh của cấu hình 1.000 ảnh (không thực thi)
    python run_all.py --profile full1000 --dry-run

    # Tái lập nhanh dữ liệu + chạy M2 + xuất bảng chấm điểm trên tập smoke20 (không cần GPU)
    python run_all.py --profile smoke20 --skip-inference

    # Chạy toàn bộ từ sinh dữ liệu, suy luận GPU đến bảng kết quả
    python run_all.py --profile full1000
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

REPO_ROOT = Path(__file__).resolve().parent

ProfileName = Literal["smoke20", "pilot200", "full1000", "real40"]
StepName = Literal["data", "infer", "m2", "m3", "eval"]

ALL_PROFILES: tuple[ProfileName, ...] = ("smoke20", "pilot200", "full1000", "real40")
DEFAULT_STEPS: tuple[StepName, ...] = ("data", "infer", "m2", "eval")
ALL_VALID_STEPS: tuple[StepName, ...] = ("data", "infer", "m2", "m3", "eval")


@dataclass(frozen=True)
class ModelSpec:
    """Cấu hình dòng lệnh tối ưu cho từng VLM theo `Models_benchmark.md`."""

    slug: str
    repo_id: str
    extra_runner_args: tuple[str, ...]


DEFAULT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        slug="qianfan",
        repo_id="baidu/Qianfan-OCR",
        extra_runner_args=(
            "--quantization",
            "mxfp4_w4a16",
            "--optimization-level",
            "3",
            "--performance-mode",
            "interactivity",
        ),
    ),
    ModelSpec(
        slug="qwen35",
        repo_id="Qwen/Qwen3.5-4B",
        extra_runner_args=(),
    ),
)

MODEL_BY_SLUG: dict[str, ModelSpec] = {m.slug: m for m in DEFAULT_MODELS}


@dataclass(frozen=True)
class ProfileConfig:
    """Thông số quy mô dữ liệu và hậu tố file cho từng profile thực nghiệm."""

    name: ProfileName
    n_base: int
    use_smoke_subset: bool
    tag: str
    subdir: str | None = None
    expected_rows: int | None = None
    fixed_metadata: Path | None = None


PROFILES: dict[ProfileName, ProfileConfig] = {
    "smoke20": ProfileConfig(
        name="smoke20",
        n_base=40,
        use_smoke_subset=True,
        tag="smoke20",
        subdir=None,
        expected_rows=20,
    ),
    "pilot200": ProfileConfig(
        name="pilot200",
        n_base=40,
        use_smoke_subset=False,
        tag="pilot200",
        subdir=None,
        expected_rows=200,
    ),
    "full1000": ProfileConfig(
        name="full1000",
        n_base=200,
        use_smoke_subset=False,
        tag="full1000",
        subdir="full1000",
        expected_rows=1000,
    ),
    "real40": ProfileConfig(
        name="real40",
        n_base=40,
        use_smoke_subset=False,
        tag="real40",
        fixed_metadata=REPO_ROOT / "data" / "real" / "labels.jsonl",
        expected_rows=40,
    ),
}

VALID_M3_PERTURBATIONS: tuple[str, ...] = ("diffusion_noise", "glyph_blur", "blank")


def _format_cmd(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def _run_step_cmd(cmd: Sequence[str], *, dry_run: bool, label: str) -> None:
    printable = _format_cmd(cmd)
    if dry_run:
        print(f"[DRY-RUN | {label}] {printable}")
        return

    print(f"\n>>> [{label}] {printable}")
    env = os.environ.copy()
    if "MPLCONFIGDIR" not in env and not os.access(os.path.expanduser("~"), os.W_OK):
        mpl_dir = Path(tempfile.gettempdir()) / "faithocr_mpl"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        env["MPLCONFIGDIR"] = str(mpl_dir)
    t0 = time.perf_counter()
    completed = subprocess.run(list(cmd), cwd=str(REPO_ROOT), env=env, check=False)
    elapsed = time.perf_counter() - t0
    if completed.returncode != 0:
        raise RuntimeError(
            f"Bước [{label}] thất bại với mã thoát {completed.returncode}: {printable}"
        )
    print(f"<<< [{label}] Hoàn tất ({elapsed:.2f}s)")


def resolve_data_dir(profile_cfg: ProfileConfig, base_data_dir: Path) -> Path:
    """Trả về thư mục dữ liệu riêng cho profile để tránh ghi đè chéo `pilot200` ↔ `full1000`."""
    return base_data_dir / profile_cfg.subdir if profile_cfg.subdir else base_data_dir


def resolve_metadata_path(profile_cfg: ProfileConfig, data_out_dir: Path) -> Path:
    """Trả về đường dẫn file `metadata*.jsonl` tương ứng với profile."""
    if profile_cfg.fixed_metadata is not None:
        return profile_cfg.fixed_metadata
    profile_dir = resolve_data_dir(profile_cfg, data_out_dir)
    if profile_cfg.use_smoke_subset:
        return profile_dir / "metadata_smoke20.jsonl"
    return profile_dir / "metadata.jsonl"


def raw_output_path(raw_dir: Path, model_slug: str, prompt_variant: str, mode: str, tag: str) -> Path:
    """Định dạng chuẩn tên file dự đoán JSONL trong `results/raw/`."""
    return raw_dir / f"{model_slug}_{prompt_variant}_{mode}_{tag}.jsonl"


def m2_output_path(raw_dir: Path, model_slug: str, prompt_variant: str, strategy: str, tag: str) -> Path:
    """Định dạng chuẩn tên file kết quả M2 trong `results/raw/`."""
    prefix = f"{model_slug}_m2_{strategy}" if prompt_variant == "baseline" else f"{model_slug}_{prompt_variant}_m2_{strategy}"
    return raw_dir / f"{prefix}_{tag}.jsonl"


def m3_output_path(raw_dir: Path, model_slug: str, prompt_variant: str, perturbation: str, mode: str, tag: str) -> Path:
    """Định dạng chuẩn tên file kết quả M3 (VCD) trong `results/raw/`."""
    return raw_dir / f"{model_slug}_{prompt_variant}_m3_{perturbation}_{mode}_{tag}.jsonl"


def _count_nonempty_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def step_data(
    py_exe: str,
    profile_cfg: ProfileConfig,
    data_out_dir: Path,
    *,
    seed: int,
    skip_fetch_assets: bool,
    force_regenerate: bool,
    dry_run: bool,
) -> Path:
    """Bước 1: Sinh và kiểm định dữ liệu ảnh tiếng Việt tự sinh (hoặc kiểm định ảnh thật)."""
    if profile_cfg.fixed_metadata is not None:
        _run_step_cmd(
            [py_exe, "data/validate.py", str(profile_cfg.fixed_metadata)],
            dry_run=dry_run,
            label="data:validate_real",
        )
        return profile_cfg.fixed_metadata

    profile_dir = resolve_data_dir(profile_cfg, data_out_dir)
    target_meta = resolve_metadata_path(profile_cfg, data_out_dir)
    if target_meta.is_file() and not force_regenerate and not dry_run:
        actual_rows = _count_nonempty_lines(target_meta)
        try:
            display_meta = target_meta.relative_to(REPO_ROOT)
        except ValueError:
            display_meta = target_meta
        if profile_cfg.expected_rows is None or actual_rows == profile_cfg.expected_rows:
            print(f"[data] Đã có sẵn {display_meta} ({actual_rows} dòng; dùng --force-data để sinh lại).")
            return target_meta
        print(
            f"[data] Số dòng hiện tại ({actual_rows}) không khớp profile "
            f"{profile_cfg.name} ({profile_cfg.expected_rows}) -> sinh lại."
        )

    assets_dir = REPO_ROOT / "data" / "assets"
    if not skip_fetch_assets and (dry_run or not assets_dir.is_dir()):
        _run_step_cmd([py_exe, "data/fetch_assets.py"], dry_run=dry_run, label="data:fetch_assets")

    _run_step_cmd(
        [
            py_exe,
            "data/generate.py",
            "--out",
            str(profile_dir),
            "--n-base",
            str(profile_cfg.n_base),
            "--seed",
            str(seed),
        ],
        dry_run=dry_run,
        label="data:generate",
    )

    full_meta = profile_dir / "metadata.jsonl"
    _run_step_cmd(
        [py_exe, "data/validate.py", str(full_meta)],
        dry_run=dry_run,
        label="data:validate",
    )

    if profile_cfg.use_smoke_subset:
        _run_step_cmd(
            [py_exe, "data/subset.py", str(full_meta), "--out", str(target_meta)],
            dry_run=dry_run,
            label="data:subset_smoke20",
        )

    return target_meta


def step_infer(
    py_exe: str,
    models: Sequence[ModelSpec],
    prompt_variants: Sequence[str],
    metadata_path: Path,
    raw_dir: Path,
    *,
    tag: str,
    max_tokens_direct: int,
    max_tokens_think: int,
    expected_rows: int | None = None,
    skip_existing: bool = False,
    dry_run: bool,
) -> list[Path]:
    """Bước 2: Chạy suy luận vLLM cho `nothink` và `think` trên các model & biến thể prompt."""
    produced: list[Path] = []
    for m in models:
        for variant in prompt_variants:
            for mode_str, flag, max_tok in (
                ("nothink", "--no-thinking", max_tokens_direct),
                ("think", "--thinking", max_tokens_think),
            ):
                out_jsonl = raw_output_path(raw_dir, m.slug, variant, mode_str, tag)
                resume_flag = False
                if skip_existing and not dry_run and out_jsonl.is_file() and out_jsonl.stat().st_size > 0:
                    actual_rows = _count_nonempty_lines(out_jsonl)
                    try:
                        display_out = out_jsonl.relative_to(REPO_ROOT)
                    except ValueError:
                        display_out = out_jsonl
                    if expected_rows is None or actual_rows >= expected_rows:
                        print(f"[infer] Đã có sẵn {display_out} ({actual_rows} dòng), bỏ qua.")
                        produced.append(out_jsonl)
                        continue
                    print(
                        f"[infer] Phát hiện file dang dở {display_out} "
                        f"({actual_rows}/{expected_rows} dòng) -> chạy tiếp (--resume)."
                    )
                    resume_flag = True
                cmd = [
                    py_exe,
                    "models/runners.py",
                    "--model",
                    m.repo_id,
                    *m.extra_runner_args,
                    "--metadata-jsonl",
                    str(metadata_path),
                    "--prompt-variant",
                    variant,
                    flag,
                    "--max-tokens",
                    str(max_tok),
                    "--output-jsonl",
                    str(out_jsonl),
                ]
                if resume_flag:
                    cmd.append("--resume")
                _run_step_cmd(cmd, dry_run=dry_run, label=f"infer:{m.slug}:{variant}:{mode_str}")
                produced.append(out_jsonl)
    return produced


def step_m2(
    py_exe: str,
    models: Sequence[ModelSpec],
    prompt_variants: Sequence[str],
    strategies: Sequence[str],
    raw_dir: Path,
    tables_dir: Path,
    *,
    tag: str,
    dry_run: bool,
) -> list[Path]:
    """Bước 3: Chạy kiểm tra chéo M2 trên mọi cặp `(nothink, think)` hiện có."""
    produced: list[Path] = []
    for m in models:
        for variant in prompt_variants:
            direct_file = raw_output_path(raw_dir, m.slug, variant, "nothink", tag)
            think_file = raw_output_path(raw_dir, m.slug, variant, "think", tag)

            if not dry_run and (not direct_file.is_file() or not think_file.is_file()):
                print(
                    f"[m2] Bỏ qua ({m.slug}, {variant}, {tag}): chưa đủ cặp file "
                    f"{direct_file.name} / {think_file.name}."
                )
                continue

            for strat in strategies:
                out_jsonl = m2_output_path(raw_dir, m.slug, variant, strat, tag)
                summary_json = tables_dir / f"m2_diag_{m.slug}_{variant}_{strat}_{tag}.json"
                method_label = (
                    ("m2" if strat == "prefer_direct" else f"m2_{strat}")
                    if variant == "baseline"
                    else f"{variant}+m2_{strat}"
                )
                cmd = [
                    py_exe,
                    "-m",
                    "methods.crosscheck",
                    "--direct-jsonl",
                    str(direct_file),
                    "--think-jsonl",
                    str(think_file),
                    "--strategy",
                    strat,
                    "--method-name",
                    method_label,
                    "--output-jsonl",
                    str(out_jsonl),
                    "--summary-json",
                    str(summary_json),
                ]
                _run_step_cmd(cmd, dry_run=dry_run, label=f"m2:{m.slug}:{variant}:{strat}")
                produced.append(out_jsonl)
    return produced


def step_m3(
    py_exe: str,
    models: Sequence[ModelSpec],
    metadata_path: Path,
    raw_dir: Path,
    *,
    tag: str,
    perturbations: Sequence[str],
    alpha: float,
    beta: float,
    max_tokens: int,
    expected_rows: int | None = None,
    skip_existing: bool = False,
    dry_run: bool,
) -> list[Path]:
    """Bước 4 (tùy chọn): Chạy giải mã tương phản theo ảnh M3 (VCD) qua HuggingFace logits."""
    produced: list[Path] = []
    for m in models:
        for perturbation in perturbations:
            out_jsonl = m3_output_path(raw_dir, m.slug, "baseline", perturbation, "nothink", tag)
            resume_flag = False
            if skip_existing and not dry_run and out_jsonl.is_file() and out_jsonl.stat().st_size > 0:
                actual_rows = _count_nonempty_lines(out_jsonl)
                try:
                    display_out = out_jsonl.relative_to(REPO_ROOT)
                except ValueError:
                    display_out = out_jsonl
                if expected_rows is None or actual_rows >= expected_rows:
                    print(f"[m3] Đã có sẵn {display_out} ({actual_rows} dòng), bỏ qua.")
                    produced.append(out_jsonl)
                    continue
                print(
                    f"[m3] Phát hiện file dang dở {display_out} "
                    f"({actual_rows}/{expected_rows} dòng) -> chạy tiếp (--resume)."
                )
                resume_flag = True
            cmd = [
                py_exe,
                "-m",
                "methods.vcd",
                "--model",
                m.repo_id,
                "--metadata-jsonl",
                str(metadata_path),
                "--output-jsonl",
                str(out_jsonl),
                "--perturbation",
                perturbation,
                "--alpha",
                str(alpha),
                "--beta",
                str(beta),
                "--no-thinking",
                "--max-tokens",
                str(max_tokens),
            ]
            if resume_flag:
                cmd.append("--resume")
            _run_step_cmd(cmd, dry_run=dry_run, label=f"m3:{m.slug}:{perturbation}")
            produced.append(out_jsonl)
    return produced


def discover_prediction_files(
    raw_dir: Path,
    models: Sequence[ModelSpec],
    *,
    tag: str,
    planned_files: Sequence[Path],
    dry_run: bool,
) -> list[Path]:
    """Thu thập toàn bộ file JSONL dự đoán thuộc `tag` hiện tại để đưa vào `eval.metrics`."""
    if dry_run:
        seen: set[Path] = set()
        ordered: list[Path] = []
        for p in planned_files:
            if p not in seen:
                seen.add(p)
                ordered.append(p)
        if ordered:
            return ordered

    slugs = tuple(f"{m.slug}_" for m in models)
    suffix = f"_{tag}.jsonl"
    found = sorted(
        p
        for p in raw_dir.glob(f"*{suffix}")
        if p.is_file() and p.name.startswith(slugs)
    )
    return found


def step_eval(
    py_exe: str,
    metadata_path: Path,
    prediction_files: Sequence[Path],
    tables_dir: Path,
    figures_dir: Path,
    *,
    tag: str,
    dry_run: bool,
) -> None:
    """Bước 5: Chấm điểm tổng hợp CER/WER, tỉ lệ ghi đè và gọi thêm thống kê/biểu đồ nếu có."""
    if not prediction_files:
        print(f"[eval] Không tìm thấy file dự đoán `*{tag}.jsonl` nào để chấm điểm.")
        return

    out_csv = tables_dir / f"{tag}_all_methods_summary.csv"
    out_json = tables_dir / f"{tag}_all_methods_summary.json"
    out_per_sample = tables_dir / f"{tag}_all_methods_per_sample.jsonl"

    cmd = [
        py_exe,
        "-m",
        "eval.metrics",
        "--metadata",
        str(metadata_path),
        "--predictions",
        *[str(p) for p in prediction_files],
        "--strict-ids",
        "--out-csv",
        str(out_csv),
        "--out-json",
        str(out_json),
        "--out-per-sample",
        str(out_per_sample),
    ]
    _run_step_cmd(cmd, dry_run=dry_run, label=f"eval:metrics:{tag}")

    # Bảng phụ phân rã theo loại bất thường (RQ2) và độ khó ảnh (RQ2)
    for extra_group, slug in (
        ("model,mode,method,anomaly_type", "by_anomaly"),
        ("model,mode,method,difficulty", "by_difficulty"),
    ):
        sub_csv = tables_dir / f"{tag}_{slug}.csv"
        sub_cmd = [
            py_exe,
            "-m",
            "eval.metrics",
            "--metadata",
            str(metadata_path),
            "--predictions",
            *[str(p) for p in prediction_files],
            "--strict-ids",
            "--group-by",
            extra_group,
            "--out-csv",
            str(sub_csv),
        ]
        _run_step_cmd(sub_cmd, dry_run=dry_run, label=f"eval:{slug}:{tag}")

    # Dùng cùng bảng điểm từng ảnh cho kiểm định thống kê và biểu đồ.
    stats_script = REPO_ROOT / "eval" / "stats.py"
    if stats_script.is_file():
        _run_step_cmd(
            [
                py_exe,
                "-m",
                "eval.stats",
                "--per-sample",
                str(out_per_sample),
                "--out-dir",
                str(tables_dir),
            ],
            dry_run=dry_run,
            label=f"eval:stats:{tag}",
        )

    taxonomy_script = REPO_ROOT / "eval" / "taxonomy.py"
    if taxonomy_script.is_file():
        _run_step_cmd(
            [
                py_exe,
                "-m",
                "eval.taxonomy",
                "--per-sample",
                str(out_per_sample),
                "--out-dir",
                str(tables_dir),
            ],
            dry_run=dry_run,
            label=f"eval:taxonomy:{tag}",
        )

    plots_script = REPO_ROOT / "eval" / "plots.py"
    if plots_script.is_file():
        _run_step_cmd(
            [
                py_exe,
                "-m",
                "eval.plots",
                "--summary-csv",
                str(out_csv),
                "--per-sample",
                str(out_per_sample),
                "--out-dir",
                str(figures_dir),
            ],
            dry_run=dry_run,
            label=f"eval:plots:{tag}",
        )


def parse_steps(steps_arg: str | None, *, skip_inference: bool, with_m3: bool) -> list[StepName]:
    """Giải mã danh sách các bước cần chạy theo cờ dòng lệnh."""
    if steps_arg:
        raw_parts = [s.strip() for s in steps_arg.split(",") if s.strip()]
        invalid = [s for s in raw_parts if s not in ALL_VALID_STEPS]
        if invalid:
            raise ValueError(f"Bước không hợp lệ: {invalid}. Hợp lệ: {ALL_VALID_STEPS}")
        chosen = [s for s in raw_parts]  # type: ignore[misc]
    else:
        chosen = list(DEFAULT_STEPS)
        if with_m3 and "m3" not in chosen:
            chosen.insert(chosen.index("eval"), "m3")

    if skip_inference:
        chosen = [s for s in chosen if s not in ("infer", "m3")]
    return chosen  # type: ignore[return-value]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Chạy lại toàn bộ pipeline FaithOCR-VI từ sinh dữ liệu đến bảng kết quả."
    )
    ap.add_argument(
        "--profile",
        choices=ALL_PROFILES,
        default="smoke20",
        help="Quy mô thực nghiệm: smoke20 (20 ảnh), pilot200 (200 ảnh), full1000 (1.000 ảnh), real40 (40 ảnh chụp thật).",
    )
    ap.add_argument(
        "--steps",
        default=None,
        help="Danh sách bước phân cách dấu phẩy trong {data,infer,m2,m3,eval} (mặc định: data,infer,m2,eval).",
    )
    ap.add_argument(
        "--skip-inference",
        action="store_true",
        help="Bỏ qua các bước cần GPU (infer, m3); dùng file JSONL có sẵn trong results/raw/ để chạy M2 & chấm điểm.",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Bỏ qua các lượt suy luận đã có sẵn file JSONL đầu ra khác rỗng trong results/raw/.",
    )
    ap.add_argument(
        "--with-m3",
        action="store_true",
        help="Bật thêm bước giải mã tương phản theo ảnh M3 (Visual Contrastive Decoding).",
    )
    ap.add_argument(
        "--models",
        default="qianfan,qwen35",
        help="Danh sách slug model cần chạy trong {qianfan,qwen35}, phân cách dấu phẩy.",
    )
    ap.add_argument(
        "--prompts",
        default="baseline",
        help="Danh sách biến thể prompt cho infer (vd: baseline,m1_verbatim_vi,m1_anti_override_vi).",
    )
    ap.add_argument(
        "--m2-prompts",
        default="baseline",
        help="Danh sách biến thể prompt cho m2, phân cách dấu phẩy hoặc 'all' để chạy cho mọi prompt trong --prompts (mặc định: baseline).",
    )
    ap.add_argument(
        "--m2-strategies",
        default="prefer_direct,anti_override,char_guard,prefer_think",
        help="Các chiến lược trọng tài M2 cần chạy ablation (mặc định: prefer_direct,anti_override,char_guard,prefer_think).",
    )
    ap.add_argument(
        "--m3-perturbation",
        default="diffusion_noise",
        help="Một hoặc nhiều chế độ nhiễu VCD cho M3, phân cách dấu phẩy trong {diffusion_noise,glyph_blur,blank}.",
    )
    ap.add_argument("--m3-alpha", type=float, default=1.0, help="Hệ số alpha cho M3 VCD.")
    ap.add_argument("--m3-beta", type=float, default=0.1, help="Ngưỡng APC beta cho M3 VCD.")
    ap.add_argument("--seed", type=int, default=2026, help="Random seed cố định để tái lập dữ liệu (mặc định: 2026).")
    ap.add_argument("--max-tokens-direct", type=int, default=512, help="Số token tối đa chế độ nothink.")
    ap.add_argument("--max-tokens-think", type=int, default=1024, help="Số token tối đa chế độ think.")
    ap.add_argument("--skip-fetch-assets", action="store_true", help="Không chạy data/fetch_assets.py.")
    ap.add_argument("--force-data", action="store_true", help="Buộc sinh lại ảnh kể cả khi metadata đã tồn tại.")
    ap.add_argument("--python", default=sys.executable, help="Đường dẫn trình thông dịch Python dùng cho tiến trình con.")
    ap.add_argument("--dry-run", action="store_true", help="Chỉ in ra toàn bộ lệnh thực thi, không chạy thật.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    profile_cfg = PROFILES[args.profile]
    steps = parse_steps(args.steps, skip_inference=args.skip_inference, with_m3=args.with_m3)

    model_slugs = [s.strip() for s in args.models.split(",") if s.strip()]
    unknown_models = [s for s in model_slugs if s not in MODEL_BY_SLUG]
    if unknown_models:
        ap.error(f"Model slug không hợp lệ: {unknown_models}. Chọn trong {list(MODEL_BY_SLUG)}.")
    selected_models = [MODEL_BY_SLUG[s] for s in model_slugs]

    prompt_variants = [p.strip() for p in args.prompts.split(",") if p.strip()]
    m2_prompt_variants = (
        prompt_variants
        if args.m2_prompts.strip().lower() == "all"
        else [p.strip() for p in args.m2_prompts.split(",") if p.strip()]
    )
    m2_strategies = [s.strip() for s in args.m2_strategies.split(",") if s.strip()]
    m3_perturbations = [p.strip() for p in args.m3_perturbation.split(",") if p.strip()]
    unknown_perts = [p for p in m3_perturbations if p not in VALID_M3_PERTURBATIONS]
    if unknown_perts:
        ap.error(
            f"Chế độ nhiễu M3 không hợp lệ: {unknown_perts}. "
            f"Chọn trong {list(VALID_M3_PERTURBATIONS)}."
        )

    data_out_dir = REPO_ROOT / "data" / "generated"
    raw_dir = REPO_ROOT / "results" / "raw"
    tables_dir = REPO_ROOT / "results" / "tables"
    figures_dir = REPO_ROOT / "results" / "figures"

    metadata_path = resolve_metadata_path(profile_cfg, data_out_dir)
    planned_preds: list[Path] = []

    print(
        f"=== FaithOCR-VI Pipeline | profile={profile_cfg.name} | "
        f"steps={steps} | models={[m.slug for m in selected_models]} ==="
    )

    for m in selected_models:
        for variant in prompt_variants:
            for mode_str in ("nothink", "think"):
                planned_preds.append(raw_output_path(raw_dir, m.slug, variant, mode_str, profile_cfg.tag))

    if "data" in steps:
        metadata_path = step_data(
            args.python,
            profile_cfg,
            data_out_dir,
            seed=args.seed,
            skip_fetch_assets=args.skip_fetch_assets,
            force_regenerate=args.force_data,
            dry_run=args.dry_run,
        )

    if "infer" in steps:
        step_infer(
            args.python,
            selected_models,
            prompt_variants,
            metadata_path,
            raw_dir,
            tag=profile_cfg.tag,
            max_tokens_direct=args.max_tokens_direct,
            max_tokens_think=args.max_tokens_think,
            expected_rows=profile_cfg.expected_rows,
            skip_existing=args.skip_existing,
            dry_run=args.dry_run,
        )

    if "m2" in steps:
        m2_files = step_m2(
            args.python,
            selected_models,
            m2_prompt_variants,
            m2_strategies,
            raw_dir,
            tables_dir,
            tag=profile_cfg.tag,
            dry_run=args.dry_run,
        )
        planned_preds.extend(m2_files)

    if "m3" in steps:
        m3_files = step_m3(
            args.python,
            selected_models,
            metadata_path,
            raw_dir,
            tag=profile_cfg.tag,
            perturbations=m3_perturbations,
            alpha=args.m3_alpha,
            beta=args.m3_beta,
            max_tokens=args.max_tokens_direct,
            expected_rows=profile_cfg.expected_rows,
            skip_existing=args.skip_existing,
            dry_run=args.dry_run,
        )
        planned_preds.extend(m3_files)

    if "eval" in steps:
        pred_files = discover_prediction_files(
            raw_dir,
            selected_models,
            tag=profile_cfg.tag,
            planned_files=planned_preds,
            dry_run=args.dry_run,
        )
        step_eval(
            args.python,
            metadata_path,
            pred_files,
            tables_dir,
            figures_dir,
            tag=profile_cfg.tag,
            dry_run=args.dry_run,
        )

    print("\n=== Hoàn tất toàn bộ pipeline FaithOCR-VI ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
