"""
PHASE 7 (part 1) — Evaluate the YOLOv8 waste detector
========================================================
Run this AFTER training, either in Colab or locally (needs `ultralytics` installed
and the same data.yaml / dataset folder used for training).

    pip install ultralytics
    python evaluate_yolo.py --weights ../app/weights/waste_yolov8.pt --data path/to/data.yaml

What you get:
- mAP50      : mean Average Precision at IoU=0.50 (standard "how good is detection" metric)
- mAP50-95   : stricter average across IoU thresholds 0.50 to 0.95
- Precision / Recall per class
- A results image (confusion matrix, PR curve) saved automatically by Ultralytics
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt file")
    parser.add_argument("--data", type=str, required=True, help="Path to data.yaml used in training")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=args.imgsz, split="test")  # use test split if available

    print("\n===== YOLOv8 Waste Detector — Evaluation Results =====")
    print(f"mAP50    : {metrics.box.map50:.4f}")
    print(f"mAP50-95 : {metrics.box.map:.4f}")
    print(f"Mean Precision : {metrics.box.mp:.4f}")
    print(f"Mean Recall    : {metrics.box.mr:.4f}")

    print("\nPer-class mAP50-95:")
    class_names = model.names
    for i, ap in enumerate(metrics.box.maps):
        print(f"  {class_names[i]:12s}: {ap:.4f}")

    print("\nFull plots (confusion matrix, PR curve, F1 curve) are saved automatically "
          "in the 'runs/detect/val*' folder created by Ultralytics.")


if __name__ == "__main__":
    main()
