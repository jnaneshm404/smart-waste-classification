"""
PHASE 2 — Train YOLOv8 to detect waste: plastic, paper, glass, metal, cardboard, organic
==========================================================================================
HOW TO USE THIS FILE:
1. Open https://colab.research.google.com and create a New Notebook.
2. Go to Runtime -> Change runtime type -> select "GPU" (T4 is fine) -> Save.
3. Copy each block below marked "# %% CELL n" into its OWN Colab cell, in order,
   and run them one by one (Shift+Enter). Do not paste the whole file into 1 cell.
4. Read the comments above each cell -- they explain exactly what it does and what
   you might need to edit (marked with "EDIT ME").
"""

# %% CELL 1 -- Install YOLOv8 (Ultralytics library) and Roboflow (for dataset download)
!pip install -q ultralytics roboflow

# %% CELL 2 -- Check we actually got a GPU (should print something like "Tesla T4")
import torch
print("GPU available:", torch.cuda.is_available())
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - go to Runtime > Change runtime type > GPU")

# %% CELL 3 -- Download your dataset from Roboflow
# EDIT ME: Go to https://universe.roboflow.com, search "garbage classification yolov8",
# pick a project, click Download Dataset -> YOLOv8 -> "show download code", and paste
# YOUR OWN version of the 4 lines below (they include your personal API key).
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")          # EDIT ME
project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT_NAME")  # EDIT ME
dataset = project.version(1).download("yolov8")          # EDIT ME (version number)

print("Dataset downloaded to:", dataset.location)

# %% CELL 4 -- IMPORTANT: fix / verify class names
# Your downloaded dataset comes with a data.yaml file that lists its own class names.
# Open it (double-click in the Colab file browser on the left, inside the folder
# printed above) and make sure the "names:" list uses EXACTLY these 6 labels,
# in this order (rename in the yaml if the dataset used different words, e.g.
# rename "trash" or "biodegradable" -> "organic"):
#
# names: ['cardboard', 'glass', 'metal', 'organic', 'paper', 'plastic']
#
# If your dataset has fewer/extra classes, just edit the yaml's "names:" list and
# "nc:" (number of classes) to match your final 6 categories.

# %% CELL 5 -- (Optional) Merge a second Roboflow dataset if one dataset didn't have
# all 6 classes. Skip this cell if CELL 3 already gave you all 6 classes.
#
# import shutil, os
# rf2 = Roboflow(api_key="YOUR_KEY")
# project2 = rf2.workspace("ws2").project("proj2")
# dataset2 = project2.version(1).download("yolov8")
#
# for split in ["train", "valid", "test"]:
#     for sub in ["images", "labels"]:
#         src = f"{dataset2.location}/{split}/{sub}"
#         dst = f"{dataset.location}/{split}/{sub}"
#         if os.path.exists(src):
#             for f in os.listdir(src):
#                 shutil.copy(f"{src}/{f}", f"{dst}/{f}")
# print("Merged.")
# NOTE: when merging, class IDs must line up. Re-check labels or use Roboflow's
# built-in "merge datasets" project feature instead if class IDs don't match.

# %% CELL 6 -- Train YOLOv8
# We start from Ultralytics' small pretrained model (yolov8n.pt = "nano", fastest,
# good enough for a college project and light enough for free Streamlit Cloud).
from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # pretrained on COCO, we fine-tune it on our waste data

results = model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=60,            # EDIT ME: increase to 100+ if you have time/GPU quota
    imgsz=640,
    batch=16,
    patience=15,           # stop early if no improvement for 15 epochs
    project="waste_detection",
    name="yolov8n_waste",
    plots=True,
)

# %% CELL 7 -- Validate on the held-out validation set (gives mAP, precision, recall)
metrics = model.val()
print("mAP50-95:", metrics.box.map)
print("mAP50:", metrics.box.map50)
print("Per-class mAP50-95:", metrics.box.maps)

# %% CELL 8 -- Quick visual sanity check: run the trained model on a few validation images
import glob
from PIL import Image

sample_images = glob.glob(f"{dataset.location}/valid/images/*.jpg")[:5]
for img_path in sample_images:
    res = model.predict(img_path, conf=0.35, save=False)
    res[0].show()   # opens an inline plotted image with boxes + labels

# %% CELL 9 -- Save & download the trained weights
# The best checkpoint is automatically saved here:
best_weights_path = "waste_detection/yolov8n_waste/weights/best.pt"
print("Best weights saved at:", best_weights_path)

# Rename to match what the Streamlit app expects, then download it:
import shutil
shutil.copy(best_weights_path, "waste_yolov8.pt")

from google.colab import files
files.download("waste_yolov8.pt")
# -> Save this file into: smart_waste_classifier/app/weights/waste_yolov8.pt

# %% CELL 10 -- (Optional but recommended) Also upload to Hugging Face Hub for deployment
# Free deployment needs the weights hosted somewhere downloadable by URL, since large
# files usually shouldn't go directly into a git repo. Uncomment and fill in:
#
# !pip install -q huggingface_hub
# from huggingface_hub import HfApi, create_repo, upload_file
# from huggingface_hub import login
# login()  # paste a token from https://huggingface.co/settings/tokens (write access)
#
# create_repo("YOUR_USERNAME/smart-waste-yolov8", exist_ok=True)
# upload_file(
#     path_or_fileobj="waste_yolov8.pt",
#     path_in_repo="waste_yolov8.pt",
#     repo_id="YOUR_USERNAME/smart-waste-yolov8",
# )
# print("Direct download URL to put in app/model_utils.py:")
# print("https://huggingface.co/YOUR_USERNAME/smart-waste-yolov8/resolve/main/waste_yolov8.pt")
