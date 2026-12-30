# AI-Powered Smart Waste Classification System using YOLOv8 Object Detection and Environment Recognition

**A Project Report**

Name:
Roll No / ID:
Course:
Institution:
Guide/Supervisor:
Date:

---

## 1. Abstract
*(Write 150–200 words summarizing the whole project: the problem, your approach —
two-model pipeline (YOLOv8 + ResNet50) plus a rule-based recommendation engine —
and the outcome.)*

> Example opening line you can adapt: "This project presents an AI-based system
> that automatically detects waste items in images, identifies the surrounding
> environment, and recommends context-appropriate disposal actions, combining
> object detection (YOLOv8) with scene classification (ResNet50) in a single
> Streamlit web application."

## 2. Introduction
- 2.1 Problem Statement — why manual waste segregation is inefficient / why
  context matters (a plastic bottle on a beach needs different urgency than
  one at home).
- 2.2 Objectives — list your 3–4 goals (e.g., "detect 6 waste categories",
  "classify 6 environment types", "generate context-aware recommendations",
  "deploy a usable web app").
- 2.3 Scope and Limitations — mention it's trained on public datasets, limited
  classes, and works best on clear, well-lit images.

## 3. Literature Survey
*(Briefly describe 3–5 related works/papers on waste classification or object
detection you referenced. For each: paper name, method used, and how your
project differs/improves — e.g., most prior work classifies waste type only;
your system adds environment-aware recommendations.)*

## 4. System Design

### 4.1 System Architecture
Describe the pipeline:
```
Input Image (upload/webcam)
        |
        ├──> YOLOv8 Detector ──> waste type(s) + bounding boxes
        |
        └──> ResNet50 Classifier ──> environment/scene label
                        |
                        v
              Recommendation Engine (rule-based)
                        |
                        v
              Streamlit UI (annotated image + advice)
```
*(You can paste this diagram into draw.io / PowerPoint for a nicer visual if
required by your report format.)*

### 4.2 Modules
1. **Waste Object Detection Module** — YOLOv8n fine-tuned on a Roboflow dataset.
2. **Environment Recognition Module** — ResNet50 fine-tuned on filtered Places365 images.
3. **Recommendation Engine** — rule lookup table combining both outputs.
4. **Web Application** — Streamlit front-end for upload/webcam input and results display.

## 5. Dataset Description
- **Waste detection dataset:** *(name the exact Roboflow project you used, number
  of images, number of classes, train/val/test split sizes.)*
- **Scene dataset:** Places365 (MIT), filtered to 6 categories: beach, street,
  park, home, market, industrial_area — *(state how many images per class you
  ended up using after filtering/splitting.)*

## 6. Implementation

### 6.1 Tools & Technologies
Python, PyTorch, Ultralytics YOLOv8, TorchVision (ResNet50), Streamlit, Google
Colab (training), Streamlit Community Cloud (deployment).

### 6.2 Training Details
- YOLOv8: base model `yolov8n.pt`, image size 640, epochs *(fill in your final
  number)*, batch size 16.
- ResNet50: ImageNet-pretrained, last block (`layer4`) + classifier head
  fine-tuned, image size 224, epochs 15, Adam optimizer, lr=1e-4.

### 6.3 Code Structure
*(Reference your repo structure from README.md — list the key files:
`app.py`, `model_utils.py`, `recommendations.py`, training scripts.)*

## 7. Results

### 7.1 YOLOv8 Detection Performance
*(Paste your evaluate_yolo.py output here: mAP50, mAP50-95, per-class results.
Include the confusion matrix / PR curve images Ultralytics generates.)*

| Metric | Value |
|---|---|
| mAP50 | |
| mAP50-95 | |
| Precision | |
| Recall | |

### 7.2 Scene Classifier Performance
*(Paste your evaluate_classifier.py output: accuracy, classification report,
confusion matrix image.)*

| Metric | Value |
|---|---|
| Accuracy | |
| Macro F1 | |

### 7.3 Sample Outputs
*(Insert 3–4 screenshots of the Streamlit app: original image, annotated
detection, scene label, and recommendation text, for different scenarios —
e.g. plastic on a beach, organic waste in a market.)*

## 8. Testing
*(Briefly describe how you manually tested the app: different lighting
conditions, multiple objects in one image, webcam vs upload, edge cases like
no waste detected.)*

## 9. Conclusion and Future Scope
- Conclusion: summarize what the system achieves.
- Future scope ideas: add more waste classes, use a larger/better-labeled
  detection dataset, add a mobile app version, add real-time video detection,
  integrate with municipal waste-collection APIs, add multilingual support.

## 10. References
1. Ultralytics YOLOv8 documentation — https://docs.ultralytics.com
2. He, K. et al., "Deep Residual Learning for Image Recognition" (ResNet), CVPR 2016.
3. Zhou, B. et al., "Places: A 10 Million Image Database for Scene Recognition," IEEE TPAMI, 2017.
4. Roboflow Universe — https://universe.roboflow.com
5. Streamlit Documentation — https://docs.streamlit.io
6. *(add the specific Roboflow dataset citation you used)*
