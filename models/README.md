# Models Directory

Store downloaded pretrained baseline weights (e.g., `yolo11n.pt`, `yolov8n.pt`) or custom fine-tuned project checkpoints (`best.pt`) here.

Large `.pt` / `.onnx` binary artifacts are excluded from Git via `.gitignore` unless explicitly required for a release bundle. When running offline or inside a container without external model download access, bake or mount the required `.pt` file into `models/`.
