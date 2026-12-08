# User Manual

## What the application does

Traffic & Safety Vision runs object detection over still images, uploaded videos, batches of images, or a single camera snapshot. It labels eight COCO categories: person, bicycle, car, motorcycle, bus, truck, traffic light, and stop sign. It can show annotated media and export JSON/CSV results. It is a prototype; detections require human review.

## Requirements

- Python 3.11 or newer, per project configuration.
- Dependencies installed from `requirements.txt`.
- Internet access on first run if the configured model weights are not already present, or pre-populated weights in `models/`.
- Optional CUDA-capable NVIDIA GPU for faster processing; CPU fallback is supported.

## Start the application

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-build-isolation -e . --no-deps
streamlit run app/streamlit_app.py
```

Open the local address printed by Streamlit. The actual system setup may require a PyTorch build appropriate for the machine; see the root README for CUDA-specific installation guidance.

## Analyze an image

1. Open the Analyze view and select image input.
2. Upload a supported image file.
3. Review the selected model and confidence/IoU settings; defaults are yolo11s.pt, confidence 0.25, and IoU threshold 0.45.
4. Run inference and inspect the annotated image and detection table.
5. Download annotated media and JSON/CSV results if offered.

## Analyze video or a batch

Select the uploaded-video workflow and choose a video within configured limits. Video processing may sample frames according to stride and maximum-frame settings; it is not continuous live streaming. For a local image directory, use:

```powershell
python scripts/run_inference.py --source data/samples --output-dir outputs/samples/batch_out
```

Single-file examples:

```powershell
python scripts/run_inference.py --source data/samples/sample_traffic_frame.jpg --output-dir outputs/samples
python scripts/run_inference.py --source data/samples/car-detection.mp4 --max-frames 120 --output-dir outputs/samples
```

## Camera snapshot

Open Camera Snapshot, allow the browser camera permission, capture one still frame, and run inference. The feature analyzes a single capture; it does not stream or continuously record camera video.

## Understand the output

Each box shows the predicted class and confidence score. Confidence is the model’s score, not a guarantee of correctness. Objects outside the eight supported classes may be ignored or misclassified. Small, distant, occluded, or unusual objects are more likely to be missed. Review outputs before acting on them.

## Troubleshooting

| Problem | Suggested action |
|---|---|
| Model download/load fails | Check network access or place the selected checkpoint under `models/`; confirm config weight name |
| Image/video cannot be opened | Use supported formats and verify the file is not corrupt; try a smaller file |
| No detections appear | Confirm the class is in supported categories; try a lower confidence threshold and inspect the original media |
| Processing is slow | Use GPU where available, reduce image size or video frame count, or choose a smaller checkpoint |
| Camera permission denied | Allow camera access in browser settings and reload the app |
| Export is missing | Confirm processing completed and check the configured output directory/download controls |

## Data and privacy

Uploads may be held temporarily for processing. On AWS, task storage is ephemeral by default and files are not durably archived. Do not upload sensitive media unless the deployment owner has reviewed access, retention and privacy requirements. The project does not claim production security certification.
