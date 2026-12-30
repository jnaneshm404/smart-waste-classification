"""
PHASE 5 — The Streamlit Web App
=================================
Run locally with:   streamlit run app/app.py
Deploy on Streamlit Community Cloud by pointing it at this file (see README.md).
"""

import pandas as pd
from PIL import Image
import streamlit as st

from model_utils import (
    DEFAULT_SCENE_CLASSES,
    load_scene_classifier,
    load_yolo_model,
    run_full_inference,
)

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Waste Classification System",
    page_icon="♻️",
    layout="wide",
)

st.title("♻️ AI-Powered Smart Waste Classification System")
st.caption(
    "Upload a photo or use your webcam. The system detects waste items "
    "(plastic, paper, glass, metal, cardboard, organic), recognizes the "
    "environment using Places365 (top-5 keyword mapping), and gives "
    "context-aware disposal recommendations."
)


# ------------------------------------------------------------------
# Load models ONCE and cache them (critical for Streamlit Cloud speed)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLOv8 waste detector...")
def get_yolo():
    return load_yolo_model()


@st.cache_resource(show_spinner="Loading Places365 scene classifier...")
def get_classifier():
    return load_scene_classifier()


yolo_model = get_yolo()
classifier_model, places_categories = get_classifier()

if yolo_model is None:
    st.warning(
        "⚠️ YOLOv8 waste detector weights (`app/weights/waste_yolov8.pt`) were not found. "
        "Environment recognition will still run, but waste detection requires uploading the "
        "weights file or setting `YOLO_WEIGHTS_URL`."
    )

if classifier_model is None or not places_categories:
    st.warning(
        "⚠️ Places365 scene classifier could not be loaded automatically. "
        "You can still select the environment manually in the sidebar, or check "
        "internet access / place `resnet50_places365.pth.tar` and "
        "`categories_places365.txt` in `app/weights/`."
    )


# ------------------------------------------------------------------
# Sidebar controls
# ------------------------------------------------------------------
st.sidebar.header("Settings")
conf_threshold = st.sidebar.slider(
    "Detection confidence threshold",
    min_value=0.05,
    max_value=0.9,
    value=0.25,
    step=0.05,
    help="Lower = detects more objects but may include false positives.",
)
input_mode = st.sidebar.radio("Image source", ["Upload an image", "Use webcam"])

override_options = ["Auto-detect"] + [
    c.replace("_", " ").title() for c in DEFAULT_SCENE_CLASSES
]
selected_override = st.sidebar.selectbox(
    "Environment override",
    override_options,
    index=0,
    help="Leave on 'Auto-detect' to use Places365 + top-5 keyword mapping.",
)
scene_override = (
    None
    if selected_override == "Auto-detect"
    else selected_override.lower().replace(" ", "_")
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Waste classes:** plastic, paper, glass, metal, cardboard, organic")
st.sidebar.markdown(
    "**Environments:** " + ", ".join(c.replace("_", " ") for c in DEFAULT_SCENE_CLASSES)
)


# ------------------------------------------------------------------
# Image input
# ------------------------------------------------------------------
image = None

if input_mode == "Upload an image":
    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
else:
    camera_file = st.camera_input("Take a photo")
    if camera_file is not None:
        image = Image.open(camera_file).convert("RGB")


# ------------------------------------------------------------------
# Run inference and display results
# ------------------------------------------------------------------
if image is not None:
    with st.spinner("Analyzing image..."):
        result = run_full_inference(
            yolo_model,
            classifier_model,
            places_categories,
            image,
            conf_threshold=conf_threshold,
            scene_override=scene_override,
        )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detected Waste (annotated)")
        st.image(result["annotated_image"], channels="BGR", use_container_width=True)

    st.markdown("---")

    # Scene result: final mapped environment + raw top Places365 class
    scene = result["scene"]
    env_display = scene["label"].replace("_", " ").title()
    raw_top_display = scene["raw_top_label"].replace("_", " ").replace("/", " / ")
    raw_top_conf = scene["raw_top_confidence"] * 100

    env_col, raw_col = st.columns(2)
    with env_col:
        conf_label = (
            "Manual override"
            if scene.get("is_overridden")
            else f"{scene['confidence'] * 100:.1f}% mapped confidence"
        )
        st.metric("🌍 Mapped Environment", env_display, delta=conf_label)

    with raw_col:
        st.metric(
            "🔎 Raw Top Places365 Class",
            raw_top_display,
            delta=f"{raw_top_conf:.1f}% model confidence",
        )

    if scene.get("fallback_applied") and scene.get("fallback_reason"):
        st.caption(f"ℹ️ Fallback rule applied: {scene['fallback_reason']}")
    elif scene.get("is_low_confidence") and not scene.get("is_overridden"):
        st.caption(
            "⚠️ Low confidence scene match. You can use **Environment override** in the sidebar if needed."
        )

    with st.expander("See top-5 Places365 predictions & mapped environment scores"):
        tab_top5, tab_env = st.tabs(["Top-5 Places365", "Mapped Environments"])
        with tab_top5:
            if scene["top_predictions"]:
                top5_df = pd.DataFrame(
                    [
                        {
                            "Rank": i + 1,
                            "Places365 Class": lbl.replace("_", " ").replace("/", " / "),
                            "Confidence": f"{prob * 100:.1f}%",
                        }
                        for i, (lbl, prob) in enumerate(scene["top_predictions"])
                    ]
                )
                st.table(top5_df)
            else:
                st.write("No Places365 predictions available.")

        with tab_env:
            probs_df = pd.DataFrame(
                sorted(scene["all_probs"].items(), key=lambda x: -x[1]),
                columns=["Environment", "Score"],
            )
            probs_df["Environment"] = probs_df["Environment"].str.replace("_", " ").str.title()
            probs_df["Score"] = (probs_df["Score"] * 100).round(1).astype(str) + "%"
            st.table(probs_df)

    st.info(result["summary"])

    st.markdown("---")

    # Detections + recommendations
    st.subheader("🗑️ Waste Detection Results & Recommendations")
    if yolo_model is None:
        st.info("Upload `app/weights/waste_yolov8.pt` or set `YOLO_WEIGHTS_URL` to enable waste detection.")
    elif len(result["recommendations"]) == 0:
        st.success("No waste detected in this image. ✅")
    else:
        for rec in result["recommendations"]:
            with st.container(border=True):
                c1, c2 = st.columns([1, 3])
                with c1:
                    st.metric(rec["waste_type"].title(), f"{rec['confidence'] * 100:.1f}% conf.")
                with c2:
                    st.write(rec["recommendation"])

else:
    st.info("👆 Upload an image or take a photo with your webcam to get started.")

st.markdown("---")
st.caption(
    "Built with YOLOv8 (Ultralytics), Places365 ResNet50, and Streamlit. "
    "College project — AI-Powered Smart Waste Classification System."
)
