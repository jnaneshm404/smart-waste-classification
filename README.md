# ♻️ AI-Powered Smart Waste Classification System

Detects waste objects (plastic, paper, glass, metal, cardboard, organic) with **YOLOv8**,
recognizes the **scene/environment** (beach, street, park, home, market, industrial area)
with a **ResNet50/EfficientNet** classifier, and gives **context-aware disposal
recommendations** — all wrapped in a **Streamlit** web app you can deploy for free.

---

## 0. How this project is organized

```
smart_waste_classifier/
│
├── README.md                        <- you are here (read this first)
│
├── colab/                           <- run these in Google Colab (training)
│   ├── 01_train_yolov8_waste_detection.py
│   └── 02_train_environment_classifier.py
│
├── app/                             <- the deployable Streamlit application
│   ├── app.py                       <- main app (run with `streamlit run app.py`)
│   ├── model_utils.py               <- loads models + runs inference
│   ├── recommendations.py           <- the "brain" that combines waste + scene
│   ├── requirements.txt             <- for Streamlit Cloud
│   └── weights/                     <- your trained .pt / .pth files go here
│
├── evaluation/                      <- scripts to measure model accuracy
│   ├── evaluate_yolo.py
│   └── evaluate_classifier.py
│
└── docs/
    └── PROJECT_REPORT_TEMPLATE.md   <- fill this in for your submission
```

## 1. The big picture (in plain English)

Think of the system as **two separate AI specialists working together**, plus a
**rulebook**:

1. **Specialist A — YOLOv8 (Object Detector):** Looks at the photo and draws boxes
   around waste items, labeling each one: `plastic`, `paper`, `glass`, `metal`,
   `cardboard`, or `organic`.
2. **Specialist B — ResNet50/EfficientNet (Scene Classifier):** Looks at the *whole*
   photo (ignoring individual objects) and decides what kind of place it is:
   `beach`, `street`, `park`, `home`, `market`, or `industrial area`.
3. **The Rulebook — `recommendations.py`:** Takes what both specialists said
   ("there's plastic, and this is a beach") and looks up the right advice
   ("Marine litter — collect and recycle; avoid single-use plastic near coastlines").

The Streamlit app is just the **front desk**: it takes your photo, sends it to both
specialists, and displays their combined answer nicely.

## 2. What you will do, step by step

| Phase | What you do | Where |
|---|---|---|
| Phase 1 | Get datasets (free, public) | Section 3 below |
| Phase 2 | Train YOLOv8 waste detector | `colab/01_train_yolov8_waste_detection.py` in Google Colab |
| Phase 3 | Train scene classifier | `colab/02_train_environment_classifier.py` in Google Colab |
| Phase 4 | Combine both models + rules | `app/model_utils.py`, `app/recommendations.py` |
| Phase 5 | Run the Streamlit app locally | `app/app.py` |
| Phase 6 | Deploy to Streamlit Community Cloud | Section 7 below |
| Phase 7 | Evaluate your models | `evaluation/` scripts |
| Phase 8 | Write your project report | `docs/PROJECT_REPORT_TEMPLATE.md` |

Everything below explains each phase in detail. Full code is already written in the
files — you mostly need to **run** things in order.

## 3. Phase 1 — Datasets (100% free & public)

### For YOLOv8 waste detection (needs bounding boxes)
Use **Roboflow Universe** — thousands of people have already labeled waste-detection
datasets in YOLO format, free to download.

1. Go to https://universe.roboflow.com
2. Search: `garbage classification yolov8` or `waste detection` or `trash detection 6 classes`
3. Pick a project whose classes are close to: `plastic, paper, glass, metal,
   cardboard, organic` (many are named `trash, cardboard, glass, metal, paper,
   plastic` — that's exactly what we need, `trash`/`biodegradable` maps to `organic`).
   Good search terms that tend to return usable projects: `"garbage classification"`,
   `"TACO trash"`, `"recyclable waste detection"`.
4. Click **Download this Dataset → YOLOv8 → show download code**. Roboflow gives you
   a Python snippet with your personal API key, like:
   ```python
   from roboflow import Roboflow
   rf = Roboflow(api_key="YOUR_KEY")
   project = rf.workspace("workspace-name").project("project-name")
   dataset = project.version(1).download("yolov8")
   ```
   This snippet is already dropped into `colab/01_train_yolov8_waste_detection.py` —
   just paste your own version in the marked spot.
5. If you can't find one dataset with all 6 classes, download 2–3 smaller
   Roboflow datasets and merge them (instructions inside the training script).

**Backup dataset (no sign-up needed):** [TACO — Trash Annotations in Context](
http://tacodataset.org/) (COCO-format, ~1500 images, 60 categories you can regroup
into your 6 classes). Also fine: Kaggle's [TrashNet](
https://www.kaggle.com/datasets/feyzazkefe/trashnet) for extra training images
(classification-only, so use it as *extra pretraining data*, not for bounding boxes).

### For scene/environment classification
Use **Places365** (by MIT — the standard academic dataset for scene recognition,
365 categories, free, no login).

- Small validation set (recommended, ~2GB): http://data.csail.mit.edu/places/places365/val_256.tar
- Category list: http://data.csail.mit.edu/places/places365/categories_places365.txt

We only need 6 of its 365 categories, and the training script automatically filters:
`beach`, `street`, `park`, `home` (mapped from `living_room` / `home_office` /
`house`), `market` (mapped from `market/indoor` + `market/outdoor`), and
`industrial_area` (mapped from `industrial_area` / `factory`).

> 💡 Beginner tip: you do **not** need to manually download 365 folders. The Colab
> script downloads the small val set, reads the official label file, and copies only
> the images belonging to our 6 target categories into a clean folder structure.

## 4. Environment used

- **Training:** Google Colab (free GPU: Runtime → Change runtime type → GPU)
- **App development & deployment:** Streamlit Community Cloud (free)
- **Language:** Python 3.10+

## 5. Quick start (once you have trained weights)

```bash
cd smart_waste_classifier/app
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## 6. Where trained weights go

After training in Colab, download two files and place them here:

```
app/weights/waste_yolov8.pt        <- from Phase 2 (YOLOv8)
app/weights/scene_classifier.pth   <- from Phase 3 (ResNet50/EfficientNet)
```

`model_utils.py` looks for exactly these two filenames. If they're missing, the app
will show clear on-screen instructions instead of crashing (good for demos/grading).

## 7. Deployment (Phase 6) — Streamlit Community Cloud

See the full walkthrough at the bottom of this file... actually see
**Section "Deployment" inside `app/app.py`'s docstring** and the checklist below:

1. Create a **public GitHub repo**, push the whole `smart_waste_classifier/` folder.
2. Your two weight files are likely too big for a normal `git push` (GitHub soft
   limit ~100MB/file, and Streamlit Cloud has resource limits). Two easy options:
   - **Option A (recommended): Host weights on Hugging Face Hub** (free, made for
     this). Upload your `.pt`/`.pth` files to a public HF model repo, then in
     `model_utils.py` set `YOLO_WEIGHTS_URL` and `CLASSIFIER_WEIGHTS_URL` to the
     direct download links — the app auto-downloads them on first run.
   - **Option B:** Host on Google Drive (shareable link), use `gdown` (already in
     `requirements.txt`) the same way.
3. Go to https://share.streamlit.io → **New app** → connect your GitHub repo →
   set **Main file path** to `app/app.py` → Deploy.
4. First boot will take a minute or two while it installs packages and downloads
   weights. After that, it's live at a public URL you can share.

## 8. Evaluation (Phase 7)

- `evaluation/evaluate_yolo.py` → runs YOLO's built-in validator, gives you
  **mAP50, mAP50-95, precision, recall** per class.
- `evaluation/evaluate_classifier.py` → gives you **accuracy, confusion matrix,
  per-class precision/recall/F1** for the scene classifier.

## 9. Documentation (Phase 8)

Fill in `docs/PROJECT_REPORT_TEMPLATE.md` — it already has the standard college
project report sections (Abstract, Introduction, Literature Survey, System
Design, Implementation, Results, Conclusion, References) with prompts telling you
exactly what to write in each section based on what you just built.

---

Continue to `colab/01_train_yolov8_waste_detection.py` for Phase 2.
