"""Streamlit operations console for Real-Time Traffic & Safety Object Detection."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

# Ensure repository root is importable when launched via `streamlit run app/streamlit_app.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.styles import build_dashboard_css
from traffic_vision.classes import ClassMapping
from traffic_vision.config import AppConfig, load_config
from traffic_vision.detector import (
    InferenceInputError,
    YOLODetector,
    get_hardware_summary,
)
from traffic_vision.serialization import ImageInferenceResult, VideoInferenceResult

CONFIG_PATH = Path("configs/default.yaml")
st.set_page_config(
    page_title="Traffic & Safety Vision",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_cached_config(config_path: str = str(CONFIG_PATH)) -> AppConfig:
    return load_config(config_path)


@st.cache_resource(show_spinner="Loading YOLO model weights...")
def get_cached_detector(weights: str, device: str, config_path: str = str(CONFIG_PATH)) -> YOLODetector:
    cfg = load_config(config_path)
    return YOLODetector(config=cfg, weights=weights, device=device)


def discover_available_weights(cfg: AppConfig) -> list[str]:
    models_dir = Path(cfg.paths.models_dir)
    found: list[str] = []
    if models_dir.exists():
        found = sorted(p.name for p in models_dir.glob("*.pt") if p.is_file())
    for default_name in (cfg.model.weights, cfg.model.fallback_weights):
        if default_name not in found:
            found.append(default_name)
    return found


def load_json_files(directory: Path) -> list[dict[str, Any]]:
    if not directory.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["_filename"] = path.name
            records.append(data)
        except Exception:
            continue
    return records


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "active_page": "overview",
        "session_runs": 0,
        "session_total_detections": 0,
        "session_safety_detections": 0,
        "session_class_counts": {},
        "last_inference_ms": None,
        "last_source_name": None,
        "last_image_result": None,
        "last_annotated_rgb": None,
        "last_original_rgb": None,
        "last_video_result": None,
        "last_video_keyframes": [],
        "last_video_bytes": None,
        "last_video_filename": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def record_session_metrics(
    source_name: str,
    detections: list[Any],
    latency_ms: float,
) -> None:
    st.session_state["session_runs"] += 1
    st.session_state["session_total_detections"] += len(detections)
    safety_hits = sum(1 for d in detections if getattr(d, "is_safety_critical", False))
    st.session_state["session_safety_detections"] += safety_hits
    counts = dict(st.session_state["session_class_counts"])
    for d in detections:
        cname = d.class_name
        counts[cname] = counts.get(cname, 0) + 1
    st.session_state["session_class_counts"] = counts
    st.session_state["last_inference_ms"] = round(float(latency_ms), 2)
    st.session_state["last_source_name"] = source_name


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="tv-card">
            <div class="tv-card-label">{label}</div>
            <div class="tv-card-value">{value}</div>
            <div class="tv-card-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(detector: YOLODetector | None) -> None:
    is_active = st.session_state["session_runs"] > 0
    badge_cls = "tv-badge" if is_active else "tv-badge tv-badge-warn"
    badge_text = "Session Active" if is_active else "Ready — awaiting media upload or sample selection"
    meta = (
        f"{detector.metadata.weights_name} · {detector.device.upper()}"
        if detector is not None
        else "Model not loaded"
    )
    st.markdown(
        f"""
        <div class="tv-hero">
            <div class="tv-hero-title">Traffic & Safety Vision</div>
            <div class="tv-hero-sub">Real-time YOLO road-user & safety infrastructure detection console</div>
            <span class="{badge_cls}">{badge_text} ({meta})</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _find_sample_image(cfg: AppConfig) -> Path | None:
    candidates = [
        Path("data/samples"),
        Path(cfg.paths.samples_dir),
        Path(cfg.dataset.processed_dir) / "images" / "test",
        Path(cfg.dataset.processed_dir) / "images" / "val",
    ]
    for folder in candidates:
        if folder.exists():
            imgs = sorted(
                p
                for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            if imgs:
                return imgs[0]
    return None


def _find_sample_video() -> Path | None:
    for cand in (
        Path("data/samples/car-detection.mp4"),
        Path("outputs/samples/car-detection.mp4"),
    ):
        if cand.exists():
            return cand
    return None


def render_overview_view(
    cfg: AppConfig,
    detector: YOLODetector | None,
    eval_records: list[dict[str, Any]],
    bench_records: list[dict[str, Any]],
) -> None:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Session Detections",
            str(st.session_state["session_total_detections"]),
            f"Runs in session: {st.session_state['session_runs']}",
        )
    with c2:
        render_kpi_card(
            "Safety-Critical Hits",
            str(st.session_state["session_safety_detections"]),
            "Pedestrian, cyclist, signal, stop sign",
        )
    with c3:
        last_ms = st.session_state["last_inference_ms"]
        last_src = st.session_state["last_source_name"]
        render_kpi_card(
            "Last Inference Time",
            f"{last_ms:.1f} ms" if last_ms is not None else "—",
            last_src if last_src else "No media processed yet",
        )
    with c4:
        model_name = detector.metadata.weights_name if detector else cfg.model.weights
        dev = detector.device if detector else cfg.model.device
        render_kpi_card(
            "Active Model",
            model_name,
            f"{dev} · imgsz {cfg.model.imgsz}",
        )

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Session Class Distribution")
        counts = st.session_state["session_class_counts"]
        if counts:
            df = pd.DataFrame(
                [{"class": k, "detections": v} for k, v in sorted(counts.items(), key=lambda x: -x[1])]
            )
            fig = px.bar(
                df,
                x="class",
                y="detections",
                color="class",
                template="plotly_dark",
                title="Current Session Detections by Class",
            )
            fig.update_layout(
                paper_bgcolor="#111A2E",
                plot_bgcolor="#0B1220",
                showlegend=False,
                height=340,
                margin=dict(l=20, r=20, t=44, b=20),
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info(
                "No session detections recorded yet. Open **Analyze** to upload traffic imagery/video or run one of the sample assets."
            )

    with right:
        st.subheader("Measured Benchmark & Dataset Summary")
        manifest_path = Path(cfg.dataset.processed_dir) / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            splits = manifest.get("splits", {})
            total_imgs = sum(s.get("images", 0) for s in splits.values())
            total_boxes = sum(s.get("boxes", 0) for s in splits.values())
            st.markdown(
                f"""
                <div class="tv-section">
                    <strong>Dataset:</strong> {manifest.get('source', 'Prepared YOLO Dataset')}<br/>
                    <strong>Splits:</strong> Train {splits.get('train', {}).get('images', 0)} ·
                    Val {splits.get('val', {}).get('images', 0)} ·
                    Test {splits.get('test', {}).get('images', 0)} ({total_imgs} images, {total_boxes} boxes)<br/>
                    <strong>Split Seed:</strong> {manifest.get('split_seed')} · Leakage Verified: {manifest.get('leakage_verified')}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning(
                "No prepared dataset manifest found at `data/processed/manifest.json`. Run `scripts/prepare_dataset.py`."
            )

        if eval_records:
            latest_eval = eval_records[-1]
            st.markdown(
                f"""
                <div class="tv-section">
                    <strong>Latest Evaluation ({latest_eval.get('run_id')}):</strong><br/>
                    Split: <code>{latest_eval.get('split')}</code> · Weights: <code>{latest_eval.get('model_weights')}</code><br/>
                    Precision: <b>{latest_eval.get('precision', 0):.3f}</b> ·
                    Recall: <b>{latest_eval.get('recall', 0):.3f}</b> ·
                    F1: <b>{latest_eval.get('f1', 0):.3f}</b> ·
                    mAP50: <b>{latest_eval.get('map50', 0):.3f}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if bench_records:
            latest_bench = bench_records[-1]
            st.markdown(
                f"""
                <div class="tv-section">
                    <strong>Latest Speed Benchmark ({latest_bench.get('run_id', latest_bench.get('_filename'))}):</strong><br/>
                    Device: <code>{latest_bench.get('device')}</code> ·
                    p50: <b>{latest_bench.get('p50_latency_ms')} ms</b> ·
                    p95: <b>{latest_bench.get('p95_latency_ms')} ms</b> ·
                    FPS: <b>{latest_bench.get('processed_fps')}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _display_image_analysis(
    orig_rgb: np.ndarray,
    ann_rgb: np.ndarray,
    result: ImageInferenceResult,
) -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.caption("Original Input")
        st.image(orig_rgb, width="stretch")
    with col2:
        st.caption(
            f"Annotated ({result.total_detections} objs, {result.inference_ms:.0f} ms)"
        )
        st.image(ann_rgb, width="stretch")

    st.subheader("Structured Detections")
    records = result.to_records()
    if records:
        df = pd.DataFrame(records)
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.info("No target objects exceeded the active confidence threshold.")

    st.subheader("Export Results")
    d1, d2, d3 = st.columns(3)
    ann_bgr = cv2.cvtColor(ann_rgb, cv2.COLOR_RGB2BGR)
    ok, png_buf = cv2.imencode(".png", ann_bgr)
    with d1:
        if ok:
            st.download_button(
                "Download PNG",
                data=png_buf.tobytes(),
                file_name=f"annotated_{Path(result.source_name).stem}.png",
                mime="image/png",
                width="stretch",
            )
    with d2:
        st.download_button(
            "Download JSON",
            data=result.to_json(),
            file_name=f"detections_{Path(result.source_name).stem}.json",
            mime="application/json",
            width="stretch",
        )
    with d3:
        st.download_button(
            "Download CSV",
            data=result.to_csv(),
            file_name=f"detections_{Path(result.source_name).stem}.csv",
            mime="text/csv",
            width="stretch",
        )


def render_analyze_view(
    cfg: AppConfig,
    detector: YOLODetector | None,
    conf: float,
    iou: float,
    imgsz: int,
    selected_classes: list[str],
    show_labels: bool,
    show_conf: bool,
) -> None:
    st.subheader("Image & Video Inference Workbench")
    if detector is None:
        st.error("Detector failed to load. Check weights path in the sidebar.")
        return

    tab_img, tab_vid, tab_batch = st.tabs(["Image Inference", "Video Sequence Inference", "Batch Directory"])

    with tab_img:
        c_up, c_btn = st.columns([3, 1])
        with c_up:
            uploaded_img = st.file_uploader(
                "Upload Traffic Image",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                key="img_uploader",
            )
        with c_btn:
            st.write("")
            st.write("")
            use_sample_img = st.button("Sample Image", width="stretch")

        img_bytes: bytes | None = None
        source_label = "uploaded_image"
        if uploaded_img is not None:
            img_bytes = uploaded_img.getvalue()
            source_label = uploaded_img.name
        elif use_sample_img or (st.query_params.get("demo") == "sample" and st.session_state["last_image_result"] is None):
            sample_path = _find_sample_image(cfg)
            if sample_path is not None:
                img_bytes = sample_path.read_bytes()
                source_label = sample_path.name
            else:
                st.warning("No sample image found locally. Please upload an image file.")

        if img_bytes is not None:
            try:
                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise InferenceInputError("Uploaded file could not be decoded as an image.")
                with st.spinner("Running object detection..."):
                    res, ann_bgr = detector.predict_image(
                        bgr,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        selected_classes=selected_classes,
                        draw_boxes=True,
                        show_labels=show_labels,
                        show_confidence=show_conf,
                    )
                res.source_name = source_label
                orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ann_rgb = cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB)
                st.session_state["last_image_result"] = res
                st.session_state["last_original_rgb"] = orig_rgb
                st.session_state["last_annotated_rgb"] = ann_rgb
                record_session_metrics(source_label, res.detections, res.inference_ms)
                _display_image_analysis(orig_rgb, ann_rgb, res)
            except Exception as exc:
                st.error(f"Image inference failed: {exc}")
        elif st.session_state["last_image_result"] is not None:
            _display_image_analysis(
                st.session_state["last_original_rgb"],
                st.session_state["last_annotated_rgb"],
                st.session_state["last_image_result"],
            )
        else:
            st.info("Upload a traffic/street image or click **Sample Image** to inspect detections.")

    with tab_vid:
        v_col1, v_col2, v_col3 = st.columns([2, 1, 1])
        with v_col1:
            uploaded_vid = st.file_uploader(
                "Upload Traffic Video (.mp4, .avi, .mov)",
                type=["mp4", "avi", "mov", "mkv", "webm"],
                key="vid_uploader",
            )
        with v_col2:
            frame_stride = st.number_input("Frame Stride", min_value=1, max_value=30, value=2, step=1)
        with v_col3:
            max_frames = st.number_input("Max Processed Frames", min_value=10, max_value=1200, value=120, step=10)

        run_sample_vid = st.button("Sample Video (car-detection.mp4)")
        vid_path_to_run: Path | None = None
        temp_vid_cleanup: Path | None = None

        if uploaded_vid is not None:
            size_mb = len(uploaded_vid.getvalue()) / (1024 * 1024)
            if size_mb > cfg.video.max_upload_mb:
                st.error(f"Video size {size_mb:.1f} MB exceeds {cfg.video.max_upload_mb} MB limit.")
            else:
                tmp_dir = Path(cfg.paths.temp_dir)
                tmp_dir.mkdir(parents=True, exist_ok=True)
                suffix = Path(uploaded_vid.name).suffix or ".mp4"
                tmp_in = tmp_dir / f"upload_{uploaded_vid.name}"
                tmp_in.write_bytes(uploaded_vid.getvalue())
                vid_path_to_run = tmp_in
                temp_vid_cleanup = tmp_in
        elif run_sample_vid:
            sample_vid = _find_sample_video()
            if sample_vid is not None:
                vid_path_to_run = sample_vid
            else:
                st.warning("Sample video `data/samples/car-detection.mp4` not found.")

        if vid_path_to_run is not None:
            if st.button("Run Video Detection", type="primary") or run_sample_vid:
                out_dir = Path(cfg.paths.temp_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                out_mp4 = out_dir / f"annotated_{vid_path_to_run.stem}.mp4"
                prog = st.progress(0, text="Processing video frames...")

                def _on_progress(done: int, total: int) -> None:
                    frac = min(1.0, max(0.0, done / max(1, total)))
                    prog.progress(frac, text=f"Processed {done} / ~{total} frames")

                try:
                    vid_res = detector.predict_video(
                        vid_path_to_run,
                        output_video_path=out_mp4,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        selected_classes=selected_classes,
                        frame_stride=int(frame_stride),
                        max_frames=int(max_frames),
                        show_labels=show_labels,
                        show_confidence=show_conf,
                        progress_callback=_on_progress,
                    )
                    prog.empty()
                    record_session_metrics(
                        vid_res.source_name, vid_res.detections, vid_res.total_processing_ms
                    )
                    # Extract up to 4 annotated keyframes so preview is guaranteed even if browser lacks mp4v codec
                    keyframes: list[tuple[int, np.ndarray]] = []
                    cap = cv2.VideoCapture(str(out_mp4))
                    total_out = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    if total_out > 0:
                        sample_idxs = sorted(
                            {0, total_out // 3, (2 * total_out) // 3, max(0, total_out - 1)}
                        )
                        for idx in sample_idxs:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                            ok, frame = cap.read()
                            if ok:
                                keyframes.append((idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    cap.release()
                    st.session_state["last_video_result"] = vid_res
                    st.session_state["last_video_keyframes"] = keyframes
                    st.session_state["last_video_bytes"] = None
                    st.session_state["last_video_filename"] = None
                except Exception as exc:
                    st.error(f"Video inference failed: {exc}")
                finally:
                    if temp_vid_cleanup and temp_vid_cleanup.exists():
                        temp_vid_cleanup.unlink(missing_ok=True)

        if st.session_state["last_video_result"] is not None:
            vres: VideoInferenceResult = st.session_state["last_video_result"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Processed Frames", vres.processed_frames)
            m2.metric("Total Detections", vres.total_detections)
            m3.metric("Mean Frame Inference", f"{vres.mean_frame_inference_ms:.1f} ms")
            m4.metric("Effective Throughput", f"{vres.processed_fps:.1f} FPS")

            if vres.truncated:
                st.info(f"Video processing stopped at max_frames={vres.processed_frames} limit.")

            keyframes = st.session_state["last_video_keyframes"]
            if keyframes:
                st.caption("Sample Annotated Video Keyframes")
                kcols = st.columns(len(keyframes))
                for col, (fidx, rgb) in zip(kcols, keyframes):
                    col.image(rgb, caption=f"Output frame #{fidx}", width="stretch")

            if vres.annotated_video_path and Path(vres.annotated_video_path).exists():
                vid_path_obj = Path(vres.annotated_video_path)
                vid_bytes = vid_path_obj.read_bytes()
                # Clean transient output file once loaded into session bytes
                if str(Path(cfg.paths.temp_dir)) in str(vid_path_obj):
                    vid_path_obj.unlink(missing_ok=True)
                st.session_state["last_video_bytes"] = vid_bytes
                st.session_state["last_video_filename"] = vid_path_obj.name
            if st.session_state.get("last_video_bytes"):
                vbytes: bytes = st.session_state["last_video_bytes"]
                if b"avc1" in vbytes[:4096] or b"H264" in vbytes[:4096]:
                    st.video(vbytes)
                else:
                    st.caption(
                        "Annotated MP4 generated (`mp4v` codec). Preview the keyframes above or download the full annotated MP4 below."
                    )
                d1, d2, d3 = st.columns(3)
                d1.download_button(
                    "Download Annotated MP4",
                    data=st.session_state["last_video_bytes"],
                    file_name=st.session_state.get("last_video_filename", "annotated_video.mp4"),
                    mime="video/mp4",
                    width="stretch",
                )
                d2.download_button(
                    "Download Video JSON",
                    data=vres.to_json(),
                    file_name=f"{Path(vres.source_name).stem}_detections.json",
                    mime="application/json",
                    width="stretch",
                )
                d3.download_button(
                    "Download Video CSV",
                    data=vres.to_csv(),
                    file_name=f"{Path(vres.source_name).stem}_detections.csv",
                    mime="text/csv",
                    width="stretch",
                )

            if vres.detections:
                df_v = pd.DataFrame(vres.to_records())
                st.dataframe(df_v.head(200), width="stretch", hide_index=True)

    with tab_batch:
        default_batch_dir = str(Path(cfg.dataset.processed_dir) / "images" / "test")
        batch_dir = st.text_input("Local Image Directory", value=default_batch_dir)
        if st.button("Run Batch Inference"):
            try:
                with st.spinner("Running batch directory inference..."):
                    batch_out = Path(cfg.paths.temp_dir) / "batch_preview"
                    bres = detector.predict_batch(
                        batch_dir,
                        output_dir=batch_out,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        selected_classes=selected_classes,
                    )
                st.success(
                    f"Processed {bres.total_images} images in {bres.total_inference_ms:.1f} ms "
                    f"({bres.total_detections} total detections)."
                )
                rows = [
                    {
                        "image": r.source_name,
                        "resolution": f"{r.image_width}x{r.image_height}",
                        "detections": r.total_detections,
                        "inference_ms": round(r.inference_ms, 2),
                        "classes": ", ".join(f"{k}:{v}" for k, v in r.class_counts().items()) or "none",
                    }
                    for r in bres.results
                ]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                st.download_button(
                    "Download Batch JSON",
                    data=bres.to_json(),
                    file_name="batch_inference_results.json",
                    mime="application/json",
                )
            except Exception as exc:
                st.error(f"Batch inference error: {exc}")


def render_camera_view(
    detector: YOLODetector | None,
    conf: float,
    iou: float,
    imgsz: int,
    selected_classes: list[str],
    show_labels: bool,
    show_conf: bool,
) -> None:
    st.subheader("Camera Snapshot (Single-Frame Capture)")
    st.info(
        "**Environment Note (Local & AWS ECS Deployment):** Browser-based single-frame camera capture "
        "(`st.camera_input`) runs reliably over `localhost` and HTTPS AWS ALB endpoints without WebRTC ICE/TURN server dependencies. "
        "For uploaded video-file processing, use **Analyze → Video Sequence Inference** or the CLI (`scripts/run_inference.py`)."
    )
    if detector is None:
        st.error("Model unavailable.")
        return

    cam_img = st.camera_input("Capture frame from local webcam / device camera")
    if cam_img is not None:
        arr = np.frombuffer(cam_img.getvalue(), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            res, ann_bgr = detector.predict_image(
                bgr,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                selected_classes=selected_classes,
                draw_boxes=True,
                show_labels=show_labels,
                show_confidence=show_conf,
            )
            res.source_name = "webcam_snapshot.jpg"
            record_session_metrics(res.source_name, res.detections, res.inference_ms)
            _display_image_analysis(
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB),
                res,
            )


def render_evaluation_view(
    cfg: AppConfig,
    eval_records: list[dict[str, Any]],
    bench_records: list[dict[str, Any]],
) -> None:
    st.subheader("Measured Evaluation & Benchmarks")
    if not eval_records:
        st.warning("No evaluation reports found in `outputs/evaluations/`. Run `scripts/evaluate_model.py`.")
        return

    # Cycle comparison table
    summary_rows = [
        {
            "Run ID": r.get("run_id"),
            "Split": r.get("split"),
            "Weights": r.get("model_weights"),
            "ImgSz": r.get("imgsz"),
            "Conf": r.get("confidence_threshold"),
            "Precision": r.get("precision"),
            "Recall": r.get("recall"),
            "F1": r.get("f1"),
            "mAP50": r.get("map50"),
            "mAP50-95": r.get("map50_95"),
            "Images": r.get("images_evaluated"),
        }
        for r in eval_records
    ]
    st.markdown("### Build-and-Improve Cycle Comparison")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    run_ids = [r.get("run_id", r.get("_filename")) for r in eval_records]
    selected_run_id = st.selectbox("Inspect Evaluation Run", options=run_ids, index=len(run_ids) - 1)
    selected = next(r for r in eval_records if r.get("run_id", r.get("_filename")) == selected_run_id)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Precision", f"{selected.get('precision', 0):.4f}")
    m2.metric("Recall", f"{selected.get('recall', 0):.4f}")
    m3.metric("F1 Score", f"{selected.get('f1', 0):.4f}")
    m4.metric("mAP@50", f"{selected.get('map50', 0):.4f}")
    m5.metric("mAP@50-95", f"{selected.get('map50_95', 0):.4f}")

    left, right = st.columns(2)
    with left:
        per_cls = selected.get("per_class", [])
        if per_cls:
            df_cls = pd.DataFrame(per_cls)
            df_active = df_cls[df_cls["ground_truth_count"] > 0]
            if not df_active.empty:
                fig_cls = px.bar(
                    df_active,
                    x="class_name",
                    y=["precision", "recall", "f1", "ap50"],
                    barmode="group",
                    template="plotly_dark",
                    title="Per-Class Metrics (Active GT Classes)",
                )
                fig_cls.update_layout(
                    paper_bgcolor="#111A2E",
                    plot_bgcolor="#0B1220",
                    height=380,
                    margin=dict(t=72, l=16, r=16, b=36),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig_cls, width="stretch")
            st.dataframe(df_cls, width="stretch", hide_index=True)

    with right:
        cm = selected.get("confusion_matrix")
        labels = selected.get("confusion_matrix_labels")
        if cm and labels:
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=labels,
                    y=labels,
                    colorscale="Blues",
                    text=cm,
                    texttemplate="%{text}",
                )
            )
            fig_cm.update_layout(
                title="Confusion Matrix (GT vs Predicted)",
                xaxis_title="Predicted",
                yaxis_title="Ground Truth",
                template="plotly_dark",
                paper_bgcolor="#111A2E",
                plot_bgcolor="#0B1220",
                height=420,
                margin=dict(t=64, l=16, r=16, b=36),
            )
            st.plotly_chart(fig_cm, width="stretch")

    st.markdown("### False Positive & False Negative Analysis")
    ec1, ec2 = st.columns(2)
    with ec1:
        st.write("**False Positive Cause Breakdown**")
        fp_causes = selected.get("fp_cause_breakdown", {})
        st.json(fp_causes if fp_causes else {"note": "0 false positives"})
    with ec2:
        st.write("**False Negative Cause Breakdown**")
        fn_causes = selected.get("fn_cause_breakdown", {})
        st.json(fn_causes if fn_causes else {"note": "0 false negatives"})

    err_examples = selected.get("error_examples", [])
    if err_examples:
        st.dataframe(pd.DataFrame(err_examples), width="stretch", hide_index=True)

    err_vis_dir = Path(cfg.evaluation.outputs_dir) / f"{selected_run_id}_error_examples"
    if err_vis_dir.exists():
        vis_imgs = sorted(err_vis_dir.glob("*.jpg"))[:3]
        if vis_imgs:
            st.caption("Sample Error Inspection Visualizations (Red: FP, Yellow: FN)")
            vcols = st.columns(len(vis_imgs))
            for col, p in zip(vcols, vis_imgs):
                col.image(str(p), caption=p.name, width="stretch")

    if bench_records:
        st.markdown("### Speed Benchmarks (Separate from Accuracy Runs)")
        bench_rows = [
            {
                "Run ID": b.get("run_id", b.get("_filename")),
                "Weights": b.get("weights"),
                "Device": b.get("device"),
                "ImgSz": b.get("imgsz"),
                "Mean (ms)": b.get("mean_latency_ms"),
                "p50 (ms)": b.get("p50_latency_ms"),
                "p95 (ms)": b.get("p95_latency_ms"),
                "FPS": b.get("processed_fps"),
            }
            for b in bench_records
        ]
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

    report_md_path = Path(cfg.evaluation.reports_dir) / "evaluation_report.md"
    if report_md_path.exists():
        with st.expander("View Full Technical Evaluation Report (docs/evaluation_report.md)"):
            st.markdown(report_md_path.read_text(encoding="utf-8"))


def render_dataset_and_model_view(
    cfg: AppConfig,
    detector: YOLODetector | None,
    class_mapping: ClassMapping,
) -> None:
    st.subheader("Dataset Registry & Model Configuration")
    st.markdown("### Supported Traffic & Safety Classes")
    st.dataframe(
        pd.DataFrame(class_mapping.to_summary_rows()),
        width="stretch",
        hide_index=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Prepared Dataset Status")
        manifest_path = Path(cfg.dataset.processed_dir) / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            st.write(f"**Source:** {manifest.get('source')}")
            st.write(f"**License:** {manifest.get('license')}")
            st.write(f"**Split Seed:** `{manifest.get('split_seed')}` · **Leakage Verified:** `{manifest.get('leakage_verified')}`")
            splits = manifest.get("splits", {})
            split_rows = []
            for sname, sdata in splits.items():
                row = {"Split": sname, "Images": sdata.get("images", 0), "Boxes": sdata.get("boxes", 0)}
                for cname, cnt in (sdata.get("class_boxes") or {}).items():
                    row[cname] = cnt
                split_rows.append(row)
            st.dataframe(
                pd.DataFrame(split_rows),
                width="stretch",
                hide_index=True,
            )
            val_rep = manifest.get("validation_report", {})
            st.write("**Class Distribution in Raw Validated Subset:**")
            st.bar_chart(val_rep.get("class_distribution", {}))
        else:
            st.info("Prepared dataset manifest not found.")

    with c2:
        st.markdown("### Model Checkpoints & Hardware")
        models_dir = Path(cfg.paths.models_dir)
        model_rows = []
        if models_dir.exists():
            for p in sorted(models_dir.glob("*.pt")):
                model_rows.append(
                    {
                        "Checkpoint": p.name,
                        "Size (MB)": round(p.stat().st_size / (1024 * 1024), 2),
                    }
                )
        if model_rows:
            st.dataframe(pd.DataFrame(model_rows), width="stretch", hide_index=True)
        if detector is not None:
            st.write(f"**Active Weights:** `{detector.metadata.resolved_weights_path}`")
            st.write(f"**Custom Fine-Tuned Schema:** `{detector.metadata.is_custom_dataset_model}`")
        st.write("**Runtime Hardware:**")
        st.json(get_hardware_summary())


def render_docs_view() -> None:
    st.subheader("System Documentation, Safety & Limitations")
    st.markdown(
        """
        ### Intended Use
        This application demonstrates reproducible object detection for road users and traffic safety
        infrastructure (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `traffic light`, `stop sign`)
        across still imagery, uploaded video sequences, batch folders, and single-frame browser camera snapshots.

        ### Known Limitations & Safety Considerations
        1. **Not Certified for Autonomous Driving:** This system is an evaluation and monitoring prototype. It must never be used as a sole safety-critical control signal for autonomous vehicles or automated traffic enforcement.
        2. **Unsupported Categories:** Pretrained COCO weights only detect the 80 COCO classes (filtered to 8 traffic/safety classes). Categories such as ambulances, traffic cones, speed-limit signs, or road surface defects require custom labeled training data.
        3. **Small & Distant Objects:** As confirmed in our empirical FP/FN error analysis, distant pedestrians (<24 px) and occluded road users exhibit higher false-negative rates at standard `640px` inference resolution.
        4. **Domain Shift:** Daytime, clear-weather COCO imagery does not guarantee equivalent recall under heavy rain, fog, glare, or nighttime infrared lighting.
        5. **Temporary Upload Retention:** Uploaded media is written transiently to `tmp/` during inference and deleted or overwritten per container lifecycle on AWS ECS Fargate unless optional S3 export is explicitly configured.
        """
    )
    arch_path = Path("docs/architecture.md")
    if arch_path.exists():
        with st.expander("System & AWS Architecture Reference (docs/architecture.md)"):
            st.markdown(arch_path.read_text(encoding="utf-8"))


def main() -> None:
    init_session_state()
    cfg = get_cached_config()

    with st.sidebar:
        nav_options = [
            ("overview", "Overview"),
            ("analyze", "Analyze"),
            ("camera", "Camera Snapshot"),
            ("evaluation", "Evaluation"),
            ("dataset", "Dataset & Model"),
            ("docs", "Documentation & Limitations"),
        ]
        nav_labels = [label for _, label in nav_options]
        nav_keys = [key for key, _ in nav_options]
        qp_page = st.query_params.get("page")
        if qp_page in nav_keys and "qp_applied" not in st.session_state:
            st.session_state["active_page"] = qp_page
            st.session_state["qp_applied"] = True
        cur_idx = nav_keys.index(st.session_state["active_page"]) if st.session_state["active_page"] in nav_keys else 0
        selected_label = st.radio("Navigation", options=nav_labels, index=cur_idx)
        active_page = next(key for key, lbl in nav_options if lbl == selected_label)
        st.session_state["active_page"] = active_page

        st.markdown("---")
        st.subheader("Detection Configuration")
        available_weights = discover_available_weights(cfg)
        default_w_idx = available_weights.index(cfg.model.weights) if cfg.model.weights in available_weights else 0
        selected_weights = st.selectbox("Model Weights", options=available_weights, index=default_w_idx)

        device_options = ["auto", "cpu", "cuda:0"]
        selected_device = st.selectbox("Compute Device", options=device_options, index=0)
        conf_val = st.slider("Confidence Threshold", min_value=0.05, max_value=0.95, value=float(cfg.model.confidence), step=0.05)
        iou_val = st.slider("NMS IoU Threshold", min_value=0.10, max_value=0.90, value=float(cfg.model.iou_threshold), step=0.05)
        imgsz_val = st.select_slider("Inference Image Size", options=[320, 480, 640, 800, 960], value=int(cfg.model.imgsz))

        detector: YOLODetector | None = None
        try:
            detector = get_cached_detector(selected_weights, selected_device)
            active_mapping = detector.class_mapping
        except Exception as exc:
            st.error(f"Model load error: {exc}")
            active_mapping = ClassMapping.from_config(cfg.classes)

        selected_classes = st.multiselect(
            "Target Classes",
            options=active_mapping.names,
            default=active_mapping.names,
        )
        show_labels = st.checkbox("Show class labels", value=True)
        show_conf = st.checkbox("Show confidence scores", value=True)

    st.markdown(build_dashboard_css(), unsafe_allow_html=True)
    render_hero(detector)

    eval_records = load_json_files(Path(cfg.evaluation.outputs_dir))
    bench_records = load_json_files(Path(cfg.evaluation.benchmarks_dir))

    if active_page == "overview":
        render_overview_view(cfg, detector, eval_records, bench_records)
    elif active_page == "analyze":
        render_analyze_view(
            cfg, detector, conf_val, iou_val, imgsz_val, selected_classes, show_labels, show_conf
        )
    elif active_page == "camera":
        render_camera_view(
            detector, conf_val, iou_val, imgsz_val, selected_classes, show_labels, show_conf
        )
    elif active_page == "evaluation":
        render_evaluation_view(cfg, eval_records, bench_records)
    elif active_page == "dataset":
        render_dataset_and_model_view(cfg, detector, active_mapping)
    elif active_page == "docs":
        render_docs_view()


if __name__ == "__main__":
    main()
