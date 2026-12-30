"""
PHASE 7 (part 2) — Evaluate the scene classifier
===================================================
Run this AFTER training (locally or in Colab):

    pip install torch torchvision scikit-learn seaborn matplotlib
    python evaluate_classifier.py --weights ../app/weights/scene_classifier.pth \
        --val_dir /content/scene_dataset_split/val

What you get:
- Overall accuracy
- Per-class precision / recall / F1 (classification_report)
- A confusion matrix plot saved as confusion_matrix.png
"""

import argparse
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

IMG_SIZE = 224


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--val_dir", type=str, required=True, help="ImageFolder-style val directory")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.weights, map_location=device)
    class_names = checkpoint["class_names"]

    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, len(class_names)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_ds = datasets.ImageFolder(args.val_dir, transform=val_tf)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    print("\n===== Scene Classifier — Evaluation Results =====")
    print(classification_report(all_labels, all_preds, target_names=val_ds.classes))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=val_ds.classes, yticklabels=val_ds.classes)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Scene Classifier — Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("\nConfusion matrix saved to confusion_matrix.png")


if __name__ == "__main__":
    main()
