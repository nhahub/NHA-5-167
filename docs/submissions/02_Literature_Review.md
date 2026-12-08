# Literature Review

## Purpose

This review frames the project’s choice of a one-stage detector, pretrained object classes, and a reproducible evaluation workflow. It is background for this capstone, not a claim that a broad traffic-surveillance literature review or field study was performed.

## Object detection approaches

Object detection predicts both a category and a location for each object. The original YOLO paper presents detection as a single network prediction problem and emphasizes a unified, fast end-to-end approach. This design aligns with an interactive tool that needs boxes and labels from uploaded media. Region-proposal approaches such as Faster R-CNN provide a contrasting two-stage design: candidate regions are proposed and then classified/refined. The project does not compare these families experimentally; it evaluates selected Ultralytics YOLO checkpoints available in its code and reports measured speed/quality for the tested configurations.

## Dataset and transfer learning

COCO was designed around common objects in context and provides diverse everyday scenes with object annotations. The repository uses a 450-image stratified subset from COCO 2017 validation data, mapped to eight traffic-relevant classes. Pretrained COCO weights provide a practical starting point, but the labels do not cover every road-safety concept, and natural-image validation data does not establish performance on Egyptian roads or other deployment domains. Small and distant objects remain a material challenge in the project’s own error analysis.

## Evaluation methodology

Precision and recall describe different error trade-offs: precision reflects the fraction of predictions that match an object, while recall reflects the fraction of labeled objects found. F1 summarizes their harmonic mean at a selected operating point. Average precision aggregates the precision-recall curve; mAP reports a mean across classes and, in mAP@50-95, stricter overlap thresholds. In this project, predictions and labels are matched by IoU, confidence filtering and NMS settings are recorded, validation is used for model/threshold selection, and the test split is held out until selection is complete. The test subset is small, especially for bus, bicycle, and stop sign, so point estimates have substantial sampling uncertainty.

## Project-specific evidence

The selected yolo11s configuration (image size 640, confidence 0.25) scored 0.8205 precision, 0.6312 recall, 0.7135 F1, 0.7149 mAP@50, and 0.5020 mAP@50-95 on 63 held-out images containing 507 boxes. On the same split, the yolov8n baseline scored 0.7905, 0.5582, 0.6543, 0.6167, and 0.4125. A separate CPU benchmark recorded 8.99 FPS for yolo11s, while GPU measurements on an RTX 3050 recorded roughly 39-50 FPS. These are local measurements and should not be generalized to other devices, camera conditions, or deployment workloads.

## Limitations and implications

The subset comes from COCO validation imagery, not a purpose-built local road dataset. Rare classes have few test instances. Pretrained categories limit what can be detected without labeled custom training. Fine-tuning the nano model on only 323 training images regressed against the pretrained baseline in the reported experiment, reinforcing the need for adequate representative data and controlled validation. Therefore, the system is an assistive demonstration and evaluation tool, not an autonomous enforcement or safety-critical decision system.

## References

1. Redmon, J., Divvala, S., Girshick, R., and Farhadi, A. (2016). “You Only Look Once: Unified, Real-Time Object Detection.” CVPR. https://openaccess.thecvf.com/content_cvpr_2016/html/Redmon_You_Only_Look_CVPR_2016_paper.html
2. Ren, S., He, K., Girshick, R., and Sun, J. (2015). “Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks.” NeurIPS. https://proceedings.neurips.cc/paper_files/paper/2015/hash/14bfa6bb14875e45bba028a21ed38046-Abstract.html
3. Lin, T.-Y. et al. (2014). “Microsoft COCO: Common Objects in Context.” ECCV. https://arxiv.org/abs/1405.0312
4. Ultralytics. “YOLO11.” Model documentation. https://docs.ultralytics.com/models/yolo11/
5. Ultralytics. “Detection.” Task documentation. https://docs.ultralytics.com/tasks/detect/
6. Project-specific experimental results and dataset protocol: [Evaluation report](../evaluation_report.md) and [dataset and licensing notes](../dataset_and_licensing.md).
