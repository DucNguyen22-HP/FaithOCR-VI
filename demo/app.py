"""FaithOCR-VI Interactive Demo (Streamlit).

Chạy ứng dụng từ thư mục gốc repo:
    streamlit run demo/app.py

Tính năng chính:
- Tab 1 (Case Inspector): Soi 1.040+ ảnh (real40, full1000, pilot200, smoke20),
  tô màu diff ký tự giữa Ground Truth và dự đoán, mở xem chuỗi <think>...</think>,
  và bộ nút "Ca kinh điển" tải từ `demo/showcase_cases.json`.
- Tab 2 (Interactive Dashboard): Biểu đồ tương tác RQ1–RQ3, đường đánh đổi Pareto
  (Ghi đè vs Độ trễ) kèm nhánh cải tiến M2-Selective, và phân rã 8 nhóm lỗi.
- Tab 3 (Live OCR Sandbox): Sinh ảnh tiếng Việt tại chỗ hoặc upload ảnh thật,
  chấm rủi ro ghi đè tức thì bằng từ điển Viet74K (`assess_override_risk`), và cổng
  cắm chạy Live GPU (nếu có `demo/live_inference.py`) kèm video backup an toàn.
"""

from __future__ import annotations

import multiprocessing as _mp

_IS_MP_WORKER = (
    __name__ == "__mp_main__"
    or _mp.current_process().name != "MainProcess"
)

if not _IS_MP_WORKER:
    import base64
    import difflib
    import html
    import json
    import sys
    import unicodedata
    from pathlib import Path
    from typing import Any

    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    REPO_ROOT = Path(__file__).resolve().parent.parent
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from methods.crosscheck import assess_override_risk, load_vi_syllable_lexicon  # noqa: E402

    TABLES_DIR = REPO_ROOT / "results" / "tables"
    RAW_DIR = REPO_ROOT / "results" / "raw"
    DEMO_DIR = REPO_ROOT / "demo"
    SHOWCASE_PATH = DEMO_DIR / "showcase_cases.json"
    DEFAULT_FONT_PATH = REPO_ROOT / "data" / "assets" / "fonts" / "NotoSans.ttf"
    MONO_FONT_PATH = REPO_ROOT / "data" / "assets" / "fonts" / "RobotoMono.ttf"

    PROFILE_LABELS = {
        "real40": "real40 — 40 ảnh chụp thật",
        "full1000": "full1000 — 1.000 ảnh chuẩn",
        "pilot200": "pilot200 — 200 ảnh thử nghiệm",
        "smoke20": "smoke20 — 20 ảnh kiểm thử nhanh",
    }

    MODEL_SLUG = {
        "Qwen/Qwen3.5-4B": "qwen35",
        "baidu/Qianfan-OCR": "qianfan",
    }

    OUTCOME_BADGE = {
        "override": ("🔴 Ghi đè (Override)", "#fee2e2", "#991b1b"),
        "faithful": ("🟢 Trung thực (Faithful)", "#dcfce7", "#166534"),
        "other_error": ("🟡 Lỗi khác (Other Error)", "#fef3c7", "#92400e"),
        "control": ("🔵 Đối chứng (Control)", "#dbeafe", "#1e40af"),
    }

    KEY_METHOD_ORDER = [
        ("nothink", "baseline", "Baseline (nothink)"),
        ("think", "baseline", "Baseline (think)"),
        ("nothink", "m1_verbatim_vi", "M1 Verbatim (nothink)"),
        ("think", "m1_verbatim_vi", "M1 Verbatim (think)"),
        ("crosscheck", "m2_anti_override", "M2 Anti-Override"),
        ("crosscheck", "m2_prefer_think", "M2 Prefer-Think"),
        ("nothink", "m3_vcd_diffusion_noise", "M3 VCD (diffusion_noise)"),
        ("nothink", "m3_vcd_blank", "M3 VCD (blank)"),
        ("nothink", "m3_vcd_glyph_blur", "M3 VCD (glyph_blur)"),
    ]


    # ==========================================================================
    # 1. Tiện ích nạp dữ liệu (có cache) & hiển thị diff ký tự
    # ==========================================================================


    def _nfc(text: str) -> str:
        return unicodedata.normalize("NFC", text or "").replace("\r\n", "\n").strip()


    @st.cache_data(show_spinner=False)
    def load_ocr_font_css() -> str:
        """Nhúng font RobotoMono nội bộ (base64) để tránh lệch dấu tiếng Việt trên Chrome/WSL."""
        if not MONO_FONT_PATH.is_file():
            return ""
        b64 = base64.b64encode(MONO_FONT_PATH.read_bytes()).decode("ascii")
        return (
            "@font-face {"
            " font-family: 'FaithOCRMono';"
            f" src: url('data:font/ttf;base64,{b64}') format('truetype');"
            " font-weight: 100 900;"
            " font-style: normal;"
            " font-display: swap;"
            " }"
        )


    @st.cache_data(show_spinner=False)
    def load_showcase_cases() -> list[dict[str, Any]]:
        if not SHOWCASE_PATH.is_file():
            return []
        return json.loads(SHOWCASE_PATH.read_text(encoding="utf-8"))


    @st.cache_data(show_spinner=False)
    def load_summary_csv(profile: str) -> pd.DataFrame:
        path = TABLES_DIR / f"{profile}_all_methods_summary.csv"
        if not path.is_file():
            return pd.DataFrame()
        return pd.read_csv(path)


    @st.cache_data(show_spinner=False)
    def load_taxonomy_csv(profile: str) -> pd.DataFrame:
        path = TABLES_DIR / f"{profile}_error_taxonomy.csv"
        if not path.is_file():
            return pd.DataFrame()
        return pd.read_csv(path)


    @st.cache_data(show_spinner=False)
    def load_by_group_csv(profile: str, group_kind: str) -> pd.DataFrame:
        path = TABLES_DIR / f"{profile}_by_{group_kind}.csv"
        if not path.is_file():
            return pd.DataFrame()
        return pd.read_csv(path)


    @st.cache_data(show_spinner=False)
    def load_m2_selective_csv() -> pd.DataFrame:
        path = TABLES_DIR / "full1000_m2_selective_summary.csv"
        if not path.is_file():
            return pd.DataFrame()
        return pd.read_csv(path)


    @st.cache_data(show_spinner=False)
    def load_per_sample_df(profile: str) -> pd.DataFrame:
        path = TABLES_DIR / f"{profile}_all_methods_per_sample.jsonl"
        if not path.is_file():
            return pd.DataFrame()
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)


    @st.cache_data(show_spinner=False)
    def load_error_review_df(profile: str) -> pd.DataFrame:
        path = TABLES_DIR / f"{profile}_error_review.csv"
        if not path.is_file():
            return pd.DataFrame()
        return pd.read_csv(path)


    @st.cache_data(show_spinner=False)
    def load_reasoning_map(profile: str, model: str, method: str = "baseline") -> dict[str, str]:
        slug = MODEL_SLUG.get(model)
        if not slug:
            return {}
        raw_path = RAW_DIR / f"{slug}_{method}_think_{profile}.jsonl"
        if not raw_path.is_file():
            return {}
        out: dict[str, str] = {}
        with raw_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("reasoning"):
                    out[str(obj["id"])] = str(obj["reasoning"])
        return out


    @st.cache_data(show_spinner=False)
    def load_real_image_map() -> dict[str, Path]:
        labels_path = REPO_ROOT / "data" / "real" / "labels.jsonl"
        mapping: dict[str, Path] = {}
        if labels_path.is_file():
            with labels_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    p = REPO_ROOT / str(obj["image_path"])
                    if p.is_file():
                        mapping[str(obj["id"])] = p
        return mapping


    def resolve_image_path(profile: str, sample_id: str) -> Path | None:
        if profile == "real40":
            return load_real_image_map().get(sample_id)
        candidates = [
            REPO_ROOT / "data" / "generated" / "full1000" / "images" / f"{sample_id}.png",
            REPO_ROOT / "data" / "generated" / "images" / f"{sample_id}.png",
        ]
        for p in candidates:
            if p.is_file():
                return p
        return None


    def render_char_diff_html(gt: str, pred: str) -> str:
        """Tô màu từng ký tự khác biệt giữa Ground Truth (`gt`) và dự đoán (`pred`)."""
        gt_n = _nfc(gt)
        pred_n = _nfc(pred)
        if not pred_n:
            return (
                '<span style="background:#fee2e2;color:#991b1b;padding:2px 6px;'
                'border-radius:4px;font-weight:600;">[CHUỖI RỖNG — chạm trần token hoặc bỏ sót]</span>'
            )
        if gt_n == pred_n:
            return f'<span style="color:#166534;">{html.escape(pred_n)}</span>'

        sm = difflib.SequenceMatcher(None, gt_n, pred_n)
        parts: list[str] = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            g_seg = html.escape(gt_n[i1:i2])
            p_seg = html.escape(pred_n[j1:j2])
            if tag == "equal":
                parts.append(p_seg)
            elif tag == "replace":
                parts.append(
                    f'<span style="background:#fee2e2;color:#991b1b;text-decoration:line-through;'
                    f'padding:0 2px;border-radius:3px;">{g_seg}</span>'
                    f'<span style="background:#fef08a;color:#854d0e;font-weight:700;'
                    f'padding:0 2px;border-radius:3px;">{p_seg}</span>'
                )
            elif tag == "delete":
                parts.append(
                    f'<span style="background:#fee2e2;color:#991b1b;text-decoration:line-through;'
                    f'padding:0 2px;border-radius:3px;">{g_seg}</span>'
                )
            elif tag == "insert":
                parts.append(
                    f'<span style="background:#ffedd5;color:#9a3412;font-weight:700;'
                    f'padding:0 2px;border-radius:3px;">+{p_seg}</span>'
                )
        return "".join(parts).replace("\n", "<br>")


    def render_badge_html(outcome: str, is_empty: bool = False) -> str:
        if is_empty:
            return (
                '<span style="background:#f3f4f6;color:#374151;padding:2px 8px;'
                'border-radius:12px;font-size:0.82rem;font-weight:600;">⚪ Rỗng (Truncated)</span>'
            )
        label, bg, fg = OUTCOME_BADGE.get(outcome, (outcome, "#f3f4f6", "#374151"))
        return (
            f'<span style="background:{bg};color:{fg};padding:2px 8px;'
            f'border-radius:12px;font-size:0.82rem;font-weight:600;">{label}</span>'
        )


    def fallback_render_vi_image(text: str, difficulty: str = "clean") -> Image.Image:
        """Sinh ảnh tiếng Việt đơn giản bằng PIL nếu chưa có module `data.render_single`."""
        try:
            from data.render_single import render_single_image  # type: ignore

            return render_single_image(text, difficulty=difficulty)
        except Exception:
            pass

        font_size = 34
        if DEFAULT_FONT_PATH.is_file():
            font = ImageFont.truetype(str(DEFAULT_FONT_PATH), font_size)
        else:
            font = ImageFont.load_default()

        lines = text.splitlines() or [text]
        width = max(560, max(len(line) for line in lines) * 20 + 64)
        height = max(140, len(lines) * 52 + 64)
        bg_color = (242, 240, 234) if difficulty == "noisy" else (255, 255, 255)
        img = Image.new("RGB", (width, height), color=bg_color)
        draw = ImageDraw.Draw(img)

        if difficulty == "noisy":
            import random

            rng = random.Random(2026)
            for _ in range(width * height // 25):
                x = rng.randint(0, width - 1)
                y = rng.randint(0, height - 1)
                v = rng.randint(175, 235)
                draw.point((x, y), fill=(v, v, v))

        y_pos = 32
        for line in lines:
            draw.text((32, y_pos), line, fill=(20, 20, 20), font=font)
            y_pos += 50

        if difficulty == "blur":
            img = img.filter(ImageFilter.GaussianBlur(radius=1.6))
        elif difficulty == "lowres":
            small = img.resize((max(1, width // 2), max(1, height // 2)), Image.Resampling.BILINEAR)
            img = small.resize((width, height), Image.Resampling.NEAREST)
        elif difficulty == "skew":
            img = img.rotate(3.5, expand=True, fillcolor=bg_color)

        return img


    # ==========================================================================
    # 2. Cấu hình trang & Sidebar
    # ==========================================================================


    st.set_page_config(
        page_title="FaithOCR-VI · Interactive Demo",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        f"""
        <style>
        {load_ocr_font_css()}
        .block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; }}
        .method-card {{
            border: 1px solid #e5e7eb;
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 10px;
            background: #ffffff;
        }}
        .ocr-output {{
            font-family: 'FaithOCRMono', 'Source Code Pro', 'Roboto Mono', 'Noto Sans', monospace;
            font-size: 0.94rem;
            line-height: 1.5;
            background: #f9fafb;
            padding: 8px 10px;
            border-radius: 6px;
            white-space: pre-wrap;
            word-break: break-word;
            font-feature-settings: "liga" 0;
        }}
        .showcase-box {{
            background: #eff6ff;
            border-left: 4px solid #2563eb;
            padding: 10px 14px;
            border-radius: 6px;
            margin-bottom: 12px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "selected_profile" not in st.session_state:
        st.session_state["selected_profile"] = "real40"
    if "selected_model" not in st.session_state:
        st.session_state["selected_model"] = "Qwen/Qwen3.5-4B"
    if "selected_sample_id" not in st.session_state:
        st.session_state["selected_sample_id"] = None
    if "showcase_note" not in st.session_state:
        st.session_state["showcase_note"] = ""

    with st.sidebar:
        st.title("🔍 FaithOCR-VI")
        st.caption("Khảo sát & Giảm thiểu ghi đè tiên nghiệm ngôn ngữ trong OCR tiếng Việt")
        st.divider()

        available_profiles = [
            p for p in ("real40", "full1000", "pilot200", "smoke20")
            if (TABLES_DIR / f"{p}_all_methods_summary.csv").is_file()
        ]
        if st.session_state["selected_profile"] not in available_profiles and available_profiles:
            st.session_state["selected_profile"] = available_profiles[0]

        profile = st.selectbox(
            "Bộ dữ liệu đang xem",
            options=available_profiles,
            index=available_profiles.index(st.session_state["selected_profile"]),
            format_func=lambda p: PROFILE_LABELS.get(p, p),
        )
        st.session_state["selected_profile"] = profile

        summary_df = load_summary_csv(profile)
        st.divider()
        st.subheader("Tóm tắt nhanh")
        if not summary_df.empty:
            n_total = int(summary_df["n_total"].iloc[0])
            n_anom = int(summary_df["n_anomaly"].iloc[0])
            n_ctrl = int(summary_df["n_control"].iloc[0])
            st.metric("Tổng số ảnh", f"{n_total:,}")
            col_a, col_b = st.columns(2)
            col_a.metric("Bất thường", f"{n_anom:,}")
            col_b.metric("Đối chứng", f"{n_ctrl:,}")
            st.metric("Số cấu hình đã chấm", f"{len(summary_df)}")

        st.divider()
        st.markdown(
            "**Kết luận cốt lõi (`full1000`):**\n"
            "- **RQ1:** Bác bỏ H1 — `think` không làm tăng ghi đè; trên Qwen3.5 giảm `23,07% → 15,07%` nhưng phát sinh `85/1000` bản rỗng.\n"
            "- **RQ2:** Ghi đè bất biến qua độ khó ảnh (ảnh `clean` vẫn ghi đè `24%`).\n"
            "- **RQ3:** `M1 Verbatim` tốt nhất toàn diện (`14,40%`, `0,79s`); `M2-Selective` giảm **3× độ trễ** M2 (`13,84s → 4,57s`); `M3 VCD` triệt tiêu `đ → ₫` (`27 → 0`)."
        )

    st.title("FaithOCR-VI · Trình diễn tương tác & Phân tích lỗi OCR tiếng Việt")

    tab1, tab2, tab3 = st.tabs(
        [
            "🔎 1. Soi ca lỗi & Chuỗi suy luận (Case Inspector)",
            "📊 2. Bảng điều khiển RQ1–RQ3 & M2-Selective",
            "🧪 3. Thử nghiệm ảnh mới (Live OCR Sandbox)",
        ]
    )


    # ==========================================================================
    # TAB 1: CASE INSPECTOR
    # ==========================================================================

    with tab1:
        showcase_cases = load_showcase_cases()
        if showcase_cases:
            st.markdown("#### ⭐ Ca kinh điển (bấm để nhảy nhanh khi bảo vệ)")
            cols = st.columns(min(4, len(showcase_cases)))
            for idx, sc in enumerate(showcase_cases):
                with cols[idx % len(cols)]:
                    if st.button(sc["title"], key=f"sc_{idx}", width="stretch"):
                        st.session_state["selected_profile"] = sc["profile"]
                        st.session_state["selected_model"] = sc["model"]
                        st.session_state["selected_sample_id"] = sc["id"]
                        st.session_state["showcase_note"] = sc["highlight"]
                        st.rerun()

        if st.session_state.get("showcase_note"):
            st.markdown(
                f'<div class="showcase-box"><strong>📌 Điểm nhấn ca đang chọn:</strong> '
                f'{html.escape(st.session_state["showcase_note"])}</div>',
                unsafe_allow_html=True,
            )

        per_df = load_per_sample_df(profile)
        review_df = load_error_review_df(profile)

        if per_df.empty:
            st.warning(f"Không tìm thấy bảng chi tiết `results/tables/{profile}_all_methods_per_sample.jsonl`.")
        else:
            models = sorted(per_df["model"].unique().tolist())
            default_model_idx = (
                models.index(st.session_state["selected_model"])
                if st.session_state["selected_model"] in models
                else 0
            )

            f1, f2, f3, f4, f5 = st.columns([1.4, 1.1, 1.0, 1.1, 1.4])
            selected_model = f1.selectbox("Mô hình", models, index=default_model_idx)
            st.session_state["selected_model"] = selected_model

            model_df = per_df[per_df["model"] == selected_model]
            base_nt = model_df[(model_df["mode"] == "nothink") & (model_df["method"] == "baseline")].copy()

            anom_opts = ["Tất cả"] + sorted(base_nt["anomaly_type"].dropna().unique().tolist())
            diff_opts = ["Tất cả"] + sorted(base_nt["difficulty"].dropna().unique().tolist())
            outcome_opts = ["Tất cả", "override", "faithful", "other_error", "control"]

            sel_anom = f2.selectbox("Loại bất thường", anom_opts)
            sel_diff = f3.selectbox("Độ khó ảnh", diff_opts)
            sel_outcome = f4.selectbox("Kết quả Baseline", outcome_opts)
            search_q = f5.text_input("Tìm theo ID hoặc nội dung", placeholder="VD: real-R02, gooogle, Huyên...")

            filtered = base_nt
            if sel_anom != "Tất cả":
                filtered = filtered[filtered["anomaly_type"] == sel_anom]
            if sel_diff != "Tất cả":
                filtered = filtered[filtered["difficulty"] == sel_diff]
            if sel_outcome != "Tất cả":
                filtered = filtered[filtered["outcome"] == sel_outcome]
            if search_q.strip():
                q = search_q.strip().lower()
                filtered = filtered[
                    filtered["id"].str.lower().str.contains(q, na=False)
                    | filtered["gt"].str.lower().str.contains(q, na=False)
                    | filtered["prediction"].str.lower().str.contains(q, na=False)
                ]

            sample_ids = filtered["id"].tolist()
            if not sample_ids:
                st.info("Không có mẫu nào khớp bộ lọc hiện tại. Hãy nới lỏng điều kiện lọc.")
            else:
                st.caption(f"Đang lọc được **{len(sample_ids)}** mẫu ảnh trên `{profile}` ({selected_model}).")
                cur_id = st.session_state.get("selected_sample_id")
                default_idx = sample_ids.index(cur_id) if cur_id in sample_ids else 0
                sample_id = st.selectbox("Chọn mẫu ảnh để soi chi tiết", sample_ids, index=default_idx)
                st.session_state["selected_sample_id"] = sample_id

                sample_rows = model_df[model_df["id"] == sample_id]
                meta_row = sample_rows.iloc[0]

                left_col, right_col = st.columns([1.05, 1.55], gap="large")

                with left_col:
                    st.subheader(f"Ảnh mẫu: `{sample_id}`")
                    img_path = resolve_image_path(profile, sample_id)
                    if img_path is not None:
                        st.image(str(img_path), width="stretch", caption=f"{img_path.name}")
                    else:
                        st.info(
                            "Ảnh tổng hợp `full1000` được `.gitignore` loại trừ khỏi Git. "
                            "Chạy `python run_all.py --profile full1000 --steps data` để sinh lại đúng 1.000 ảnh gốc trên máy này."
                        )
                        preview_img = fallback_render_vi_image(str(meta_row["gt"]), str(meta_row["difficulty"]))
                        st.image(preview_img, width="stretch", caption="Ảnh mô phỏng trực tiếp từ nhãn gốc (gt)")

                    st.markdown("**Thông tin nhãn gốc (Metadata):**")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Loại bất thường", str(meta_row["anomaly_type"]))
                    m2.metric("Độ khó", str(meta_row["difficulty"]))
                    m3.metric("Nhóm", "Đối chứng" if bool(meta_row["is_control"]) else "Bất thường")

                    st.markdown(f"**Ground Truth (`gt`):**\n```text\n{meta_row['gt']}\n```")
                    if not bool(meta_row["is_control"]) and str(meta_row.get("plausible", "")).strip():
                        st.markdown(f"**Phương án hợp lý hóa (`plausible`):**\n```text\n{meta_row['plausible']}\n```")
                        if str(meta_row.get("anomaly_gt", "")):
                            st.markdown(
                                f"Vùng đích: `{meta_row.get('anomaly_gt')}` $\\rightarrow$ dễ bị sửa thành `{meta_row.get('anomaly_plausible')}`"
                            )

                    # Hiển thị nhận xét từ error_review.csv nếu có
                    if not review_df.empty:
                        rev_hits = review_df[
                            (review_df["id"] == sample_id) & (review_df["model"] == selected_model)
                        ]
                        if not rev_hits.empty:
                            with st.expander(f"📝 Ghi chú rà soát lỗi ({len(rev_hits)} cấu hình)", expanded=False):
                                for _, rr in rev_hits.iterrows():
                                    st.markdown(
                                        f"- **`{rr['mode']} / {rr['method']}`** (`{rr['error_category']}`): {rr['nhan_xet']}"
                                    )

                with right_col:
                    st.subheader("So sánh trực tiếp các phương pháp (Diff ký tự)")
                    st.caption(
                        "Chú thích diff: chữ xanh = khớp 100% nhãn gốc · "
                        "gạch đỏ = bị mất/thay thế · nền vàng = ký tự model tự đổi/ghi đè."
                    )

                    reasoning_base = load_reasoning_map(profile, selected_model, "baseline").get(sample_id)
                    reasoning_m1 = load_reasoning_map(profile, selected_model, "m1_verbatim_vi").get(sample_id)

                    available_keys = {
                        (str(r["mode"]), str(r["method"])): r for _, r in sample_rows.iterrows()
                    }
                    ordered_cards = []
                    for mode_k, meth_k, label in KEY_METHOD_ORDER:
                        if (mode_k, meth_k) in available_keys:
                            ordered_cards.append((label, available_keys[(mode_k, meth_k)]))

                    for label, row in ordered_cards:
                        pred_txt = str(row.get("prediction", "") or "")
                        is_empty = not pred_txt.strip()
                        badge_html = render_badge_html(str(row["outcome"]), is_empty=is_empty)
                        diff_html = render_char_diff_html(str(meta_row["gt"]), pred_txt)
                        cer_pct = float(row.get("cer", 0.0)) * 100.0
                        lat_s = float(row.get("latency_s", 0.0))
                        toks = int(row.get("num_tokens", 0))

                        st.markdown(
                            f"""
                            <div class="method-card">
                              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                                <strong>{html.escape(label)}</strong>
                                <div>{badge_html}
                                  <span style="color:#6b7280;font-size:0.82rem;margin-left:8px;">
                                    CER: <b>{cer_pct:.2f}%</b> · {lat_s:.2f}s · {toks} tok
                                  </span>
                                </div>
                              </div>
                              <div class="ocr-output">
                                {diff_html}
                              </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    if reasoning_base or reasoning_m1:
                        with st.expander("🧠 Xem chuỗi suy luận `<think>...</think>` của mô hình", expanded=False):
                            if reasoning_base:
                                st.markdown("**Baseline `think` reasoning:**")
                                st.code(reasoning_base[:3000], language="text")
                            if reasoning_m1:
                                st.markdown("**M1 `m1_verbatim_vi think` reasoning:**")
                                st.code(reasoning_m1[:3000], language="text")


    # ==========================================================================
    # TAB 2: INTERACTIVE DASHBOARD (RQ1–RQ3 & M2-SELECTIVE)
    # ==========================================================================

    with tab2:
        if summary_df.empty:
            st.warning(f"Không có bảng tổng hợp cho `{profile}`.")
        else:
            st.subheader(f"Đường đánh đổi Ghi đè vs Độ trễ (Pareto) — `{profile}`")
            plot_df = summary_df.copy()
            plot_df["override_pct"] = plot_df["override_rate"] * 100.0
            plot_df["faithful_pct"] = plot_df["faithful_rate"] * 100.0
            plot_df["cer_pct"] = plot_df["cer_micro"] * 100.0
            plot_df["label"] = plot_df["mode"] + " / " + plot_df["method"]

            # Gộp thêm M2-Selective nếu đang xem full1000
            m2_sel_df = load_m2_selective_csv() if profile == "full1000" else pd.DataFrame()
            if not m2_sel_df.empty:
                sel_add = m2_sel_df.copy()
                sel_add["mode"] = "m2_selective"
                sel_add["override_pct"] = sel_add["override_rate"] * 100.0
                sel_add["faithful_pct"] = sel_add["faithful_rate"] * 100.0
                sel_add["cer_pct"] = sel_add["cer_micro"] * 100.0
                sel_add["label"] = "M2-Selective (" + sel_add["gate_mode"] + " / " + sel_add["strategy"] + ")"
                common_cols = [
                    "model", "mode", "method", "label",
                    "override_pct", "faithful_pct", "cer_pct", "mean_latency_s", "n_empty",
                ]
                combined = pd.concat([plot_df[common_cols], sel_add[common_cols]], ignore_index=True)
            else:
                combined = plot_df

            fig_pareto = px.scatter(
                combined,
                x="mean_latency_s",
                y="override_pct",
                color="model",
                symbol="mode",
                size="cer_pct",
                size_max=26,
                hover_name="label",
                hover_data={
                    "override_pct": ":.2f",
                    "faithful_pct": ":.2f",
                    "cer_pct": ":.2f",
                    "mean_latency_s": ":.2f",
                    "n_empty": True,
                },
                labels={
                    "mean_latency_s": "Độ trễ trung bình (giây / ảnh) — càng thấp càng tốt",
                    "override_pct": "Tỉ lệ ghi đè (%) — càng thấp càng tốt",
                    "cer_pct": "CER (%)",
                },
                height=460,
            )
            fig_pareto.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
            st.plotly_chart(fig_pareto, width="stretch")

            if not m2_sel_df.empty:
                st.markdown("#### 🚀 Điểm nhấn cải tiến: M2-Selective trên `full1000` (giảm chi phí suy luận)")
                c1, c2, c3, c4 = st.columns(4)
                best_sel = m2_sel_df[
                    (m2_sel_df["model"] == "Qwen/Qwen3.5-4B")
                    & (m2_sel_df["gate_mode"] == "dual_fast")
                    & (m2_sel_df["strategy"] == "anti_override")
                ].iloc[0]
                c1.metric("Lượt gọi `think`", f"{int(best_sel['n_think_called'])}/1.000", "-83,6% so với M2 cũ")
                c2.metric("Độ trễ TB (Qwen3.5)", f"{best_sel['mean_latency_s']:.2f} s", f"-{best_sel['latency_saved_pct']:.1f}% (giảm 3×)")
                c3.metric("Tỉ lệ ghi đè", f"{best_sel['override_rate']*100:.2f}%", "-3,07 đpt so với M2 anti_override")
                c4.metric("CER toàn tập / Đối chứng", f"{best_sel['cer_micro']*100:.2f}% / {best_sel['cer_control']*100:.2f}%", "0 bản rỗng")

                disp_sel = m2_sel_df.copy()
                for col in ("think_called_rate", "override_rate", "faithful_rate", "cer_micro", "cer_control"):
                    disp_sel[col] = (disp_sel[col] * 100.0).round(2)
                st.dataframe(
                    disp_sel[
                        [
                            "model", "gate_mode", "strategy", "n_think_called", "think_called_rate",
                            "override_rate", "faithful_rate", "cer_micro", "cer_control",
                            "mean_latency_s", "full_m2_mean_latency_s", "latency_saved_pct",
                        ]
                    ].rename(
                        columns={
                            "model": "Mô hình",
                            "gate_mode": "Cổng lọc",
                            "strategy": "Trọng tài",
                            "n_think_called": "Số ca gọi think",
                            "think_called_rate": "Tỉ lệ gọi think (%)",
                            "override_rate": "Ghi đè (%)",
                            "faithful_rate": "Đúng vùng (%)",
                            "cer_micro": "CER (%)",
                            "cer_control": "CER đối chứng (%)",
                            "mean_latency_s": "Độ trễ mới (s)",
                            "full_m2_mean_latency_s": "Độ trễ M2 cũ (s)",
                            "latency_saved_pct": "Tiết kiệm (%)",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

            st.divider()
            col_rq2_a, col_rq2_b = st.columns(2)

            with col_rq2_a:
                st.subheader("RQ2 · Ghi đè theo loại bất thường (Baseline)")
                by_anom = load_by_group_csv(profile, "anomaly")
                if not by_anom.empty:
                    sub = by_anom[(by_anom["method"] == "baseline") & (by_anom["mode"].isin(["nothink", "think"]))].copy()
                    sub["override_pct"] = sub["override_rate"] * 100.0
                    sub["series"] = sub["model"].str.split("/").str[-1] + " · " + sub["mode"]
                    fig_anom = px.bar(
                        sub,
                        x="anomaly_type",
                        y="override_pct",
                        color="series",
                        barmode="group",
                        labels={"anomaly_type": "Loại bất thường", "override_pct": "Tỉ lệ ghi đè (%)"},
                        height=380,
                    )
                    st.plotly_chart(fig_anom, width="stretch")

            with col_rq2_b:
                st.subheader("RQ2 · Ghi đè theo độ khó ảnh (Baseline)")
                by_diff = load_by_group_csv(profile, "difficulty")
                if not by_diff.empty:
                    sub_d = by_diff[(by_diff["method"] == "baseline") & (by_diff["mode"].isin(["nothink", "think"]))].copy()
                    sub_d["override_pct"] = sub_d["override_rate"] * 100.0
                    sub_d["series"] = sub_d["model"].str.split("/").str[-1] + " · " + sub_d["mode"]
                    fig_diff = px.bar(
                        sub_d,
                        x="difficulty",
                        y="override_pct",
                        color="series",
                        barmode="group",
                        labels={"difficulty": "Độ khó ảnh", "override_pct": "Tỉ lệ ghi đè (%)"},
                        height=380,
                    )
                    st.plotly_chart(fig_diff, width="stretch")

            st.divider()
            st.subheader("Phân rã 8 nhóm lỗi (`eval/taxonomy.py`)")
            tax_df = load_taxonomy_csv(profile)
            if not tax_df.empty:
                tax_model = st.selectbox("Chọn mô hình xem phân rã lỗi", sorted(tax_df["model"].unique()), key="tax_m")
                t_sub = tax_df[tax_df["model"] == tax_model].copy()
                t_sub["config"] = t_sub["mode"] + " / " + t_sub["method"]
                err_cols = [
                    ("n_exact_match", "Khớp tuyệt đối", "#22c55e"),
                    ("n_override", "Ghi đè (override)", "#ef4444"),
                    ("n_diacritic_only", "Chỉ lệch dấu", "#f59e0b"),
                    ("n_visual_glyph", "Lỗi thị giác/glyph", "#a855f7"),
                    ("n_empty_truncated", "Rỗng (chạm trần)", "#6b7280"),
                    ("n_formatting_only", "Định dạng / đ→₫", "#3b82f6"),
                    ("n_soft_linewrap_only", "Ngắt dòng mềm", "#06b6d4"),
                    ("n_foreign_or_hallucination", "Ảo giác / ngoại lai", "#111827"),
                ]
                fig_tax = go.Figure()
                for col_name, disp_name, color_hex in err_cols:
                    if col_name in t_sub.columns:
                        fig_tax.add_trace(
                            go.Bar(name=disp_name, x=t_sub["config"], y=t_sub[col_name], marker_color=color_hex)
                        )
                fig_tax.update_layout(barmode="stack", height=420, xaxis_tickangle=-25, yaxis_title="Số lượng ảnh")
                st.plotly_chart(fig_tax, width="stretch")


    # ==========================================================================
    # TAB 3: LIVE OCR SANDBOX
    # ==========================================================================

    with tab3:
        st.subheader("Thử nghiệm ảnh tiếng Việt mới & Cổng lọc rủi ro M2-Selective")
        st.caption(
            "Giảng viên có thể tự nhập một câu tiếng Việt bất kỳ (có sai chính tả, tên hiếm, từ giả hoặc mã) "
            "hoặc tải lên ảnh chụp từ điện thoại để kiểm thử trực tiếp."
        )

        src_mode = st.radio(
            "Chọn nguồn ảnh đầu vào",
            ["✍️ Tự gõ văn bản tiếng Việt (sinh ảnh tại chỗ)", "📷 Tải ảnh chụp thật lên (.png / .jpg)"],
            horizontal=True,
        )

        sandbox_img: Image.Image | None = None
        sandbox_text = ""

        if src_mode.startswith("✍️"):
            c_in1, c_in2 = st.columns([2.2, 1.0])
            sandbox_text = c_in1.text_area(
                "Nhập câu tiếng Việt kiểm thử",
                value="Trường Trung học Phổ thôn\nHọ tên: Đỗ Thị Huyên — https://www.gooogle.com",
                height=100,
            )
            sandbox_diff = c_in2.selectbox("Hiệu ứng độ khó ảnh", ["clean", "blur", "lowres", "skew", "noisy"])
            if sandbox_text.strip():
                sandbox_img = fallback_render_vi_image(sandbox_text, difficulty=sandbox_diff)
        else:
            uploaded = st.file_uploader("Tải lên file ảnh", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                sandbox_img = Image.open(uploaded).convert("RGB")
                sandbox_text = st.text_input("Nhập nhãn tham chiếu (tùy chọn, để chấm rủi ro / diff)", value="")

        col_s1, col_s2 = st.columns([1.1, 1.3], gap="large")
        with col_s1:
            if sandbox_img is not None:
                st.image(sandbox_img, width="stretch", caption="Ảnh đầu vào cho hệ thống OCR")
            else:
                st.info("Hãy nhập văn bản hoặc tải ảnh lên để bắt đầu.")

        with col_s2:
            st.markdown("#### 1. Bộ quét rủi ro ghi đè tức thì (`M2-Selective Gate` — CPU 0s)")
            if sandbox_text.strip():
                lex = load_vi_syllable_lexicon()
                risk_oov, reasons_oov = assess_override_risk(sandbox_text, lexicon=lex, gate_mode="oov_only")
                risk_full, reasons_full = assess_override_risk(sandbox_text, lexicon=lex, gate_mode="oov_or_name")

                if risk_full:
                    st.warning(
                        f"⚠️ **Phát hiện nguy cơ ghi đè cao!** Cổng `M2-Selective` sẽ **KÍCH HOẠT** nhánh kiểm tra chéo (`think`)."
                    )
                    for r in reasons_full:
                        st.markdown(f"- Tín hiệu rủi ro: `{r}`")
                else:
                    st.success(
                        "✅ Văn bản hoàn toàn bình thường (không có từ ngoài từ điển `Viet74K` hay cụm tên riêng lạ) "
                        "→ `M2-Selective` trả ngay kết quả `nothink` (tiết kiệm >80% độ trễ)."
                    )
            else:
                st.caption("Nhập văn bản (hoặc nhãn tham chiếu) để xem phân tích từ điển `Viet74K` tức thì.")

            st.divider()
            st.markdown("#### 2. Chạy suy luận trực tiếp trên GPU (Live Inference)")

            backup_video = DEMO_DIR / "live_demo_backup.mp4"
            live_fn = None
            gpu_ok = False
            gpu_reason = "Chưa kết nối `demo/live_inference.py`."
            try:
                from demo.live_inference import (  # type: ignore
                    SUPPORTED_LIVE_MODELS,
                    is_live_gpu_available,
                    run_live_single_image,
                )

                live_fn = run_live_single_image
                gpu_ok, gpu_reason = is_live_gpu_available()
            except Exception as exc:
                live_fn = None
                gpu_ok = False
                gpu_reason = f"Không nạp được `demo/live_inference.py`: {exc}"

            if live_fn is not None and gpu_ok:
                st.success(f"🟢 Sẵn sàng chạy Live GPU: **{gpu_reason}**")
                if sandbox_img is not None:
                    live_model = st.selectbox(
                        "Chọn VLM chạy live",
                        list(SUPPORTED_LIVE_MODELS),
                        key="live_m",
                    )
                    if st.button("🚀 Chạy Live Baseline vs M1 vs M2", type="primary"):
                        with st.spinner("Đang nạp mô hình và chạy suy luận trên GPU..."):
                            live_res = live_fn(
                                sandbox_img,
                                model=live_model,
                                reference_text=sandbox_text.strip() or None,
                            )
                        if live_res.get("status") == "ok":
                            st.caption(
                                f"Backend: `{live_res.get('backend')}` · "
                                f"Quantization: `{live_res.get('quantization')}` · "
                                f"Tổng thời gian suy luận live: **{live_res['total_live_latency_s']:.2f}s** · "
                                f"M2-Selective gọi `think`: "
                                f"**{'Có' if live_res['m2_selective'].get('think_called') else 'Không (2 lượt nhanh đồng thuận)'}**"
                            )
                            cards = [
                                ("Baseline (nothink)", live_res["baseline_nothink"]),
                                ("M1 Verbatim (nothink)", live_res["m1_verbatim_vi"]),
                                ("Baseline (think)", live_res["baseline_think"]),
                                ("M2 Anti-Override", live_res["m2_anti_override"]),
                                ("M2-Selective (dual_fast)", live_res["m2_selective"]),
                            ]
                            for card_label, item in cards:
                                pred_txt = _nfc(str(item.get("prediction", "") or ""))
                                body_html = (
                                    render_char_diff_html(sandbox_text.strip(), pred_txt)
                                    if sandbox_text.strip()
                                    else html.escape(pred_txt).replace("\n", "<br>")
                                    if pred_txt.strip()
                                    else '<span style="color:#991b1b;font-weight:600;">[CHUỖI RỖNG]</span>'
                                )
                                cer_part = (
                                    f" · CER: <b>{float(item['cer']) * 100:.2f}%</b>"
                                    if "cer" in item
                                    else ""
                                )
                                st.markdown(
                                    f"""
                                    <div class="method-card">
                                      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                                        <strong>{html.escape(card_label)}</strong>
                                        <span style="color:#6b7280;font-size:0.82rem;">
                                          {float(item.get('latency_s', 0.0)):.2f}s · {int(item.get('num_tokens', 0))} tok{cer_part}
                                        </span>
                                      </div>
                                      <div class="ocr-output">
                                        {body_html}
                                      </div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            reasoning_live = live_res["baseline_think"].get("reasoning")
                            if reasoning_live:
                                with st.expander("🧠 Chuỗi suy luận `<think>` trực tiếp", expanded=False):
                                    st.code(str(reasoning_live)[:3000], language="text")
                            with st.expander("📦 Xem JSON kết quả thô", expanded=False):
                                st.json(live_res)
                        else:
                            st.warning(f"Đã chuyển về Offline-Safe: {live_res.get('reason')}")
                            if backup_video.is_file():
                                st.video(str(backup_video))
                if backup_video.is_file():
                    with st.expander("🎬 Xem video chạy Live GPU dự phòng", expanded=False):
                        st.video(str(backup_video))
            else:
                st.info(
                    f"Chế độ **Offline-Safe** đang bật ({gpu_reason}). "
                    "Toàn bộ 1.040 ảnh đã chạy thực tế sẵn sàng trình diễn tức thì ở **Tab 1** và **Tab 2**."
                )
                if backup_video.is_file():
                    st.markdown("**🎬 Video chạy Live GPU dự phòng:**")
                    st.video(str(backup_video))
