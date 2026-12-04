"""Integration tests for YOLO image/video inference and Streamlit AppTest flows."""

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

from traffic_vision.detector import InferenceInputError, load_detector

APP_FILE = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def test_image_inference_integration(tmp_path: Path) -> None:
    sample_dir = Path("data/samples")
    candidates = sorted(
        path
        for path in sample_dir.glob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not candidates:
        processed_dir = Path("data/processed/images/test")
        candidates = sorted(
            path
            for path in processed_dir.glob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
    assert candidates, "Expected an image in data/samples/ or data/processed/images/test"
    sample_img = candidates[0]

    detector = load_detector("configs/default.yaml", weights="yolov8n.pt", device="cpu")
    out_img = tmp_path / "annotated.jpg"
    res, ann = detector.predict_image(sample_img, conf=0.25, save_annotated_path=out_img)

    assert ann is not None
    assert out_img.exists()
    assert res.image_width > 0 and res.image_height > 0
    assert res.model_weights == "yolov8n.pt"
    assert res.device == "cpu"


def test_video_inference_integration(tmp_path: Path) -> None:
    sample_vid = Path("data/samples/car-detection.mp4")
    if not sample_vid.exists():
        pytest.skip("Sample video data/samples/car-detection.mp4 not present")

    detector = load_detector("configs/default.yaml", weights="yolov8n.pt", device="cpu")
    out_mp4 = tmp_path / "out.mp4"
    res = detector.predict_video(
        sample_vid,
        output_video_path=out_mp4,
        conf=0.25,
        frame_stride=5,
        max_frames=10,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    assert res.processed_frames == 10
    assert res.processed_fps > 0


def test_invalid_media_raises_clean_errors(tmp_path: Path) -> None:
    detector = load_detector("configs/default.yaml", weights="yolov8n.pt", device="cpu")
    with pytest.raises(InferenceInputError, match="not found"):
        detector.predict_image(tmp_path / "nonexistent.jpg")

    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"not an image")
    with pytest.raises(InferenceInputError, match="Unable to decode"):
        detector.predict_image(bad_file)


def test_streamlit_app_startup_and_navigation() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=45)
    at.run()
    assert not at.exception, f"App raised exception on startup: {at.exception}"

    # Verify navigation across all views without exceptions
    nav_radio = at.sidebar.radio[0]
    for label in [
        "Analyze",
        "Camera Snapshot",
        "Evaluation",
        "Dataset & Model",
        "Documentation & Limitations",
        "Overview",
    ]:
        nav_radio.set_value(label)
        at.run()
        assert not at.exception, f"Exception on page '{label}': {at.exception}"


def test_streamlit_analyze_sample_image_flow() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Analyze")
    at.run()
    assert not at.exception

    sample_btn = [b for b in at.button if "Sample Image" in b.label]
    assert sample_btn, "Expected 'Sample Image' button on Analyze page"
    sample_btn[0].click()
    at.run()
    assert not at.exception
    assert at.session_state["session_runs"] >= 1
    assert at.session_state["last_image_result"] is not None


def test_streamlit_handles_missing_dataset_and_evaluations_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_cfg = tmp_path / "empty_cfg.yaml"
    empty_cfg.write_text(
        f"""
dataset:
  processed_dir: "{(tmp_path / 'no_data').as_posix()}"
evaluation:
  outputs_dir: "{(tmp_path / 'no_evals').as_posix()}"
  benchmarks_dir: "{(tmp_path / 'no_bench').as_posix()}"
""",
        encoding="utf-8",
    )
    import app.streamlit_app as sapp

    monkeypatch.setattr(sapp, "CONFIG_PATH", empty_cfg)
    sapp.get_cached_config.clear()
    at = AppTest.from_file(APP_FILE, default_timeout=45)
    at.run()
    assert not at.exception
    for label in ("Evaluation", "Dataset & Model"):
        at.sidebar.radio[0].set_value(label)
        at.run()
        assert not at.exception
    sapp.get_cached_config.clear()
