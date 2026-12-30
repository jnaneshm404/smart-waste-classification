"""
PHASE 3 — Train a scene classifier: beach, street, park, home, market, industrial_area
=========================================================================================
HOW TO USE THIS FILE:
Same as the YOLOv8 script: copy each "# %% CELL n" block into its own Colab cell and
run in order. Use a GPU runtime (Runtime -> Change runtime type -> GPU).

We use Places365 (MIT), a free public scene-recognition dataset, and we automatically
pull out only the 6 categories we need.
"""

# %% CELL 1 -- Install/import what we need
!pip install -q torch torchvision scikit-learn
import os, shutil, tarfile, urllib.request

# %% CELL 2 -- Download Places365 validation set (small: ~2GB, 36,500 images) + labels
# This is much smaller than the full 108GB training set and is more than enough
# images per class (100/class) for a college-project-level fine-tuned classifier.

VAL_URL = "http://data.csail.mit.edu/places/places365/val_256.tar"
CATEGORY_URL = "http://data.csail.mit.edu/places/places365/categories_places365.txt"
VAL_ANNOTATION_URL = "http://data.csail.mit.edu/places/places365/places365_val.txt"

os.makedirs("/content/places365_raw", exist_ok=True)
os.chdir("/content/places365_raw")

print("Downloading validation images (~2GB, this takes a few minutes)...")
urllib.request.urlretrieve(VAL_URL, "val_256.tar")
urllib.request.urlretrieve(CATEGORY_URL, "categories_places365.txt")
urllib.request.urlretrieve(VAL_ANNOTATION_URL, "places365_val.txt")

print("Extracting...")
with tarfile.open("val_256.tar") as tar:
    tar.extractall(".")
print("Done. Images are in /content/places365_raw/val_256")

# %% CELL 3 -- Map Places365's 365 categories down to OUR 6 target scene classes
# Places365 category file has lines like: "/b/beach 12"  (index -> name)
# We build a lookup: which Places365 index(es) belong to which of our 6 classes.

TARGET_CLASSES = {
    "beach":           ["/b/beach"],
    "street":          ["/s/street"],
    "park":            ["/p/park"],
    "home":            ["/l/living_room", "/h/home_office", "/h/house"],
    "market":          ["/m/market/indoor", "/m/market/outdoor"],
    "industrial_area": ["/i/industrial_area", "/f/factory/indoor"],
}

# Read categories file: index -> places365 name
idx_to_name = {}
with open("categories_places365.txt") as f:
    for line in f:
        name, idx = line.strip().split(" ")
        idx_to_name[int(idx)] = name

# Reverse: places365 name -> our class
name_to_ourclass = {}
for our_class, places_names in TARGET_CLASSES.items():
    for pname in places_names:
        name_to_ourclass[pname] = our_class

# Read validation annotation file: "Places365_val_00000001.jpg 0"
img_to_idx = {}
with open("places365_val.txt") as f:
    for line in f:
        img_name, idx = line.strip().split(" ")
        img_to_idx[img_name] = int(idx)

print("Target classes mapped:", list(TARGET_CLASSES.keys()))

# %% CELL 4 -- Build a clean ImageFolder-style directory: dataset/<class_name>/*.jpg
DEST = "/content/scene_dataset"
for cls in TARGET_CLASSES:
    os.makedirs(f"{DEST}/{cls}", exist_ok=True)

copied = 0
for img_name, idx in img_to_idx.items():
    places_name = idx_to_name.get(idx)
    our_class = name_to_ourclass.get(places_name)
    if our_class is None:
        continue  # not one of our 6 classes, skip
    src = f"/content/places365_raw/val_256/{img_name}"
    if os.path.exists(src):
        shutil.copy(src, f"{DEST}/{our_class}/{img_name}")
        copied += 1

print(f"Copied {copied} images into {DEST}, organized by class.")
for cls in TARGET_CLASSES:
    n = len(os.listdir(f"{DEST}/{cls}"))
    print(f"  {cls}: {n} images")

# %% CELL 5 -- Split into train/val folders (80/20) using torchvision-friendly structure
import random
random.seed(42)

SPLIT_DEST = "/content/scene_dataset_split"
for split in ["train", "val"]:
    for cls in TARGET_CLASSES:
        os.makedirs(f"{SPLIT_DEST}/{split}/{cls}", exist_ok=True)

for cls in TARGET_CLASSES:
    files_list = os.listdir(f"{DEST}/{cls}")
    random.shuffle(files_list)
    split_point = int(0.8 * len(files_list))
    train_files, val_files = files_list[:split_point], files_list[split_point:]
    for f in train_files:
        shutil.copy(f"{DEST}/{cls}/{f}", f"{SPLIT_DEST}/train/{cls}/{f}")
    for f in val_files:
        shutil.copy(f"{DEST}/{cls}/{f}", f"{SPLIT_DEST}/val/{cls}/{f}")

print("Train/val split done.")

# %% CELL 6 -- Load data with torchvision, apply standard image augmentation
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

IMG_SIZE = 224
BATCH_SIZE = 32

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(f"{SPLIT_DEST}/train", transform=train_tf)
val_ds = datasets.ImageFolder(f"{SPLIT_DEST}/val", transform=val_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

CLASS_NAMES = train_ds.classes   # IMPORTANT: save this list, order matters!
print("Class order (remember this order!):", CLASS_NAMES)

# %% CELL 7 -- Build the model: ResNet50 pretrained on ImageNet, fine-tuned for our 6 classes
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

# Freeze early layers (they already know general image features like edges/textures),
# only fine-tune the later layers + our new classification head. This trains faster
# and needs less data -- good for a small dataset like ours.
for name, param in model.named_parameters():
    if "layer4" not in name and "fc" not in name:
        param.requires_grad = False

num_classes = len(CLASS_NAMES)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.fc.in_features, num_classes),
)
model = model.to(device)

# %% CELL 8 -- Train
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

EPOCHS = 15
best_val_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = correct / total

    # validation
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
    val_acc = val_correct / val_total

    scheduler.step()
    print(f"Epoch {epoch+1}/{EPOCHS} | train_loss={train_loss:.4f} train_acc={train_acc:.3f} val_acc={val_acc:.3f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": CLASS_NAMES,
        }, "scene_classifier.pth")

print(f"Best validation accuracy: {best_val_acc:.3f}")
print("Saved best model to scene_classifier.pth")

# %% CELL 9 -- Download the trained weights
from google.colab import files
files.download("scene_classifier.pth")
# -> Save this file into: smart_waste_classifier/app/weights/scene_classifier.pth

# %% CELL 10 -- (Optional) Upload to Hugging Face Hub for easy deployment (same as YOLO script)
# !pip install -q huggingface_hub
# from huggingface_hub import create_repo, upload_file, login
# login()
# create_repo("YOUR_USERNAME/smart-waste-scene-classifier", exist_ok=True)
# upload_file(
#     path_or_fileobj="scene_classifier.pth",
#     path_in_repo="scene_classifier.pth",
#     repo_id="YOUR_USERNAME/smart-waste-scene-classifier",
# )
# print("https://huggingface.co/YOUR_USERNAME/smart-waste-scene-classifier/resolve/main/scene_classifier.pth")
