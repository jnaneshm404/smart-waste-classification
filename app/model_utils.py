"""
PHASE 4 (part 2) — Loading both models and running combined inference
=======================================================================
This file has 3 jobs:
1. Download model files if they aren't already on disk (Streamlit Cloud friendly).
2. Load the YOLOv8 waste detector and the pretrained Places365 ResNet50 scene classifier.
3. Map top-5 Places365 predictions to the 6 waste-management environments using
   `map_environment()` and provide `run_full_inference()` for the Streamlit app.
"""

import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torchvision import models, transforms

from recommendations import ENVIRONMENT_CLASSES, get_recommendation, get_scene_summary

# ----------------------------------------------------------------------------
# CONFIG -- environment variables override defaults for deployment.
# ----------------------------------------------------------------------------
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

YOLO_WEIGHTS_PATH = os.environ.get(
    "YOLO_WEIGHTS_PATH", os.path.join(WEIGHTS_DIR, "waste_yolov8.pt")
)
YOLO_WEIGHTS_URL = os.environ.get("YOLO_WEIGHTS_URL") or None

# Official MIT CSAIL Places365 ResNet50 pretrained checkpoint + category labels
PLACES365_WEIGHTS_PATH = os.environ.get(
    "PLACES365_WEIGHTS_PATH", os.path.join(WEIGHTS_DIR, "resnet50_places365.pth.tar")
)
PLACES365_WEIGHTS_URL = os.environ.get(
    "PLACES365_WEIGHTS_URL",
    "http://places2.csail.mit.edu/models_places365/resnet50_places365.pth.tar",
)
PLACES365_CATEGORIES_PATH = os.environ.get(
    "PLACES365_CATEGORIES_PATH", os.path.join(WEIGHTS_DIR, "categories_places365.txt")
)
PLACES365_CATEGORIES_URL = os.environ.get(
    "PLACES365_CATEGORIES_URL",
    "https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt",
)

WASTE_CLASS_NAMES = ["cardboard", "glass", "metal", "organic", "paper", "plastic"]
# The 6 target environments used by recommendations.py
DEFAULT_SCENE_CLASSES = list(ENVIRONMENT_CLASSES)  # beach, street, park, home, market, industrial_area

IMG_SIZE = 224
TOP_K_SCENES = 5
SCENE_LOW_CONF_THRESHOLD = 0.35
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------------
# Places365 -> Target Environment Mapping Rules
# ----------------------------------------------------------------------------
# Exact Places365 labels (lowercased, stripped of leading "/x/") get the
# highest priority. Keyword matches handle remaining related categories.
ENVIRONMENT_KEYWORDS: Dict[str, List[str]] = {
    "beach": [
        "beach", "coast", "seaside", "shore", "ocean", "sea", "surf", "sand",
        "boardwalk", "pier", "harbor", "bayou", "lagoon", "wave", "islet",
        "promenade", "marina", "dock", "waterfront", "cove", "cliff", "reef",
        "riverbank", "lake", "canal", "water_park", "swimming_hole",
    ],
    "home": [
        "living_room", "bedroom", "kitchen", "bathroom", "dining_room",
        "home_office", "home_theater", "house", "apartment", "attic",
        "basement", "balcony", "porch", "patio", "garage", "hallway",
        "corridor", "staircase", "closet", "nursery", "playroom", "recreation_room",
        "utility_room", "laundromat", "dorm_room", "hotel_room", "dining_hall",
        "parlor", "den", "foyer", "vestibule", "childs_room", "pantry",
        "shower", "jacuzzi", "wet_bar", "bow_window", "alcove", "sunroom",
        "courtyard", "driveway", "residential_neighborhood", "manufactured_home",
        "cottage", "cabin", "chalet", "villa", "mansion", "condo", "backyard",
    ],
    "street": [
        "street", "alley", "road", "highway", "crosswalk", "downtown",
        "sidewalk", "intersection", "overpass", "underpass", "bridge",
        "roundabout", "traffic", "parking_lot", "parking_garage", "bus_station",
        "bus_interior", "subway_station", "train_station", "railway", "railroad",
        "toll_plaza", "gas_station", "car_wash", "auto_showroom", "viaduct",
        "promenade_deck", "plaza", "town_square", "skywalk", "boulevard",
        "neighborhood", "slum", "favela", "casbah", "city", "urban",
    ],
    "park": [
        "park", "garden", "botanical_garden", "picnic_area", "playground",
        "forest", "woodland", "woods", "grove", "orchard", "meadow", "lawn",
        "field", "pasture", "grass", "tree", "trail", "hiking",
        "campsite", "campground", "arboretum", "bamboo_forest", "rainforest",
        "parkway", "fountain", "gazebo", "golf_course", "soccer_field",
        "athletic_field", "baseball_field", "football_field", "playing_field",
        "tennis_court", "campus", "cemetery", "zoo", "nature", "valley",
        "hill", "mountain", "pond", "marsh", "wetland", "pasture", "vineyard",
    ],
    "market": [
        "market", "supermarket", "grocery", "bazaar", "mall", "shop",
        "store", "department_store", "convenience_store", "flea_market",
        "food_court", "bakery", "butcher", "delicatessen", "fish_market",
        "florist", "bookstore", "pharmacy", "gift_shop", "hardware_store",
        "jewelry_shop", "shoe_shop", "toyshop", "clothing_store", "candy_store",
        "coffee_shop", "cafe", "restaurant", "fastfood", "bar", "pub",
        "diner", "cafeteria", "pizzeria", "sushi_bar", "kiosk", "stall",
        "vendor", "shopping_center", "arcade", "drugstore", "general_store",
        "liquor_store", "pet_shop", "thrift", "booth",
    ],
    "industrial_area": [
        "industrial_area", "factory", "warehouse", "manufacturing",
        "construction_site", "power_plant", "oil_refinery", "oilrig",
        "refinery", "plant", "mill", "quarry", "mine", "loading_dock",
        "shipping_yard", "cargo", "hangar", "garage", "repair_shop",
        "auto_factory", "assembly_line", "engine_room", "boiler_room",
        "generator", "substation", "water_tower", "smokestack", "silo",
        "foundry", "steel", "depot", "storage_room", "server_room",
        "chemical", "recycling", "scrap", "container", "port", "shipyard",
    ],
}

# Common noisy/confusing Places365 labels that frequently appear on cluttered
# waste images (e.g. littered beach/park/street misclassified as "landfill").
# We down-weight these so meaningful context classes in top-5 can win.
NOISY_LABELS = {
    "landfill": 0.15,
    "garbage_dump": 0.15,
    "junkyard": 0.25,
    "excavation": 0.35,
    "construction_site": 0.55,
    "ruin": 0.30,
    "swamp": 0.45,
    "marsh": 0.55,
    "desert/sand": 0.45,
    "desert_road": 0.55,
    "badlands": 0.35,
    "tundra": 0.35,
    "wasteland": 0.25,
    "field/wild": 0.55,
    "cliff": 0.65,
}

# When the top-1 raw prediction is a noisy label (like landfill/garbage_dump),
# try to rescue it using strong cues from the rest of the top-5 predictions.
NOISY_RESCUE_HINTS: Dict[str, str] = {
    "beach": "beach",
    "coast": "beach",
    "ocean": "beach",
    "water": "beach",
    "sand": "beach",
    "street": "street",
    "road": "street",
    "alley": "street",
    "sidewalk": "street",
    "parking": "street",
    "park": "park",
    "forest": "park",
    "garden": "park",
    "grass": "park",
    "tree": "park",
    "yard": "park",
    "market": "market",
    "bazaar": "market",
    "store": "market",
    "shop": "market",
    "factory": "industrial_area",
    "warehouse": "industrial_area",
    "industrial": "industrial_area",
    "home": "home",
    "room": "home",
    "house": "home",
    "kitchen": "home",
}


def _normalize_places_label(raw_label: str) -> str:
    """Converts '/m/market/outdoor' or 'market/outdoor' -> 'market/outdoor'."""
    label = raw_label.strip().lower()
    label = re.sub(r"^/[a-z]/", "", label)
    return label.strip("/")


def map_environment(
    top_predictions: List[Tuple[str, float]],
    min_score: float = 0.05,
) -> Dict[str, Any]:
    """Maps top-k Places365 predictions `(raw_label, probability)` to one of
    the 6 target environments using weighted keyword scoring + fallback rules.

    Returns:
        {
            "environment": str,          # one of DEFAULT_SCENE_CLASSES or "unknown"
            "confidence": float,         # mapped confidence (0.0 - 1.0)
            "scores": Dict[str, float],  # normalized score per target environment
            "matched_signals": Dict[str, List[str]],
            "fallback_applied": bool,
            "fallback_reason": Optional[str],
        }
    """
    if not top_predictions:
        return {
            "environment": "unknown",
            "confidence": 0.0,
            "scores": {cls: 0.0 for cls in DEFAULT_SCENE_CLASSES},
            "matched_signals": {},
            "fallback_applied": True,
            "fallback_reason": "No Places365 predictions were available.",
        }

    raw_scores: Dict[str, float] = {cls: 0.0 for cls in DEFAULT_SCENE_CLASSES}
    matched_signals: Dict[str, List[str]] = {}
    fallback_applied = False
    fallback_reason: Optional[str] = None

    top_raw_clean = _normalize_places_label(top_predictions[0][0])
    top_is_noisy = any(noisy in top_raw_clean for noisy in NOISY_LABELS)

    for rank, (raw_label, prob) in enumerate(top_predictions):
        if prob <= 0:
            continue
        clean = _normalize_places_label(raw_label)
        base_name = clean.replace("/", " ").replace("_", " ")
        parts = clean.split("/")

        # Slight rank bonus favors higher-ranked predictions without ignoring top-5.
        rank_weight = 1.0 / (1.0 + 0.15 * rank)

        # Down-weight noisy/cluttered labels so genuine scene context wins.
        noise_factor = 1.0
        for noisy_key, factor in NOISY_LABELS.items():
            if noisy_key == clean or noisy_key in clean:
                noise_factor = min(noise_factor, factor)

        weighted_prob = float(prob) * rank_weight * noise_factor

        for env, keywords in ENVIRONMENT_KEYWORDS.items():
            best_match_weight = 0.0
            matched_kw = None
            for kw in keywords:
                kw_space = kw.replace("_", " ")
                # Exact segment match (e.g. "market" in "market/outdoor" or "beach")
                if kw == clean or kw in parts:
                    match_weight = 1.35
                # Whole-word / substring match on normalized name
                elif re.search(rf"\b{re.escape(kw_space)}\b", base_name):
                    match_weight = 1.0
                elif kw in clean:
                    match_weight = 0.75
                else:
                    continue

                if match_weight > best_match_weight:
                    best_match_weight = match_weight
                    matched_kw = kw

            if best_match_weight > 0.0:
                contribution = weighted_prob * best_match_weight
                raw_scores[env] += contribution
                if matched_kw:
                    matched_signals.setdefault(env, []).append(
                        f"{clean} ({prob * 100:.1f}% -> {matched_kw})"
                    )

    total_score = sum(raw_scores.values())

    # Fallback 1: If top-1 is a noisy label (e.g. "landfill") and no strong winner
    # emerged from keywords, scan top-5 labels for rescue hints.
    if top_is_noisy and total_score < min_score:
        for raw_label, prob in top_predictions[1:]:
            clean = _normalize_places_label(raw_label)
            for hint_kw, target_env in NOISY_RESCUE_HINTS.items():
                if hint_kw in clean:
                    raw_scores[target_env] += float(prob) + 0.05
                    matched_signals.setdefault(target_env, []).append(
                        f"{clean} (rescue from {top_raw_clean})"
                    )
                    fallback_applied = True
                    fallback_reason = (
                        f"Raw top-1 '{top_raw_clean}' is a cluttered/noisy scene label; "
                        f"rescued using '{clean}' from top-5."
                    )
                    break
            if fallback_applied:
                break
        total_score = sum(raw_scores.values())

    # Fallback 2: If top-1 was noisy AND another environment won via top-5 scoring.
    if top_is_noisy and total_score >= min_score and not fallback_applied:
        fallback_applied = True
        fallback_reason = (
            f"Raw top-1 '{top_raw_clean}' was down-weighted as a cluttered/noisy label "
            "in favor of stronger context cues in top-5."
        )

    # Fallback 3: If still nothing matched at all, map noisy outdoor scenes to
    # street (safer public-space default than leaving it blank), else "unknown".
    if total_score < min_score:
        if "desert/sand" in top_raw_clean or "sand" in top_raw_clean:
            raw_scores["beach"] = 0.20
            fallback_applied = True
            fallback_reason = f"No strong keyword match; '{top_raw_clean}' mapped to beach."
        elif top_is_noisy:
            raw_scores["street"] = 0.15
            fallback_applied = True
            fallback_reason = (
                f"Raw top-1 '{top_raw_clean}' had no clear context cue in top-5; "
                "defaulted to street for public-litter guidance."
            )
        else:
            return {
                "environment": "unknown",
                "confidence": 0.0,
                "scores": {cls: 0.0 for cls in DEFAULT_SCENE_CLASSES},
                "matched_signals": matched_signals,
                "fallback_applied": True,
                "fallback_reason": (
                    f"None of the top-{len(top_predictions)} Places365 classes matched "
                    "a known environment rule."
                ),
            }
        total_score = sum(raw_scores.values())

    normalized_scores = {
        cls: (raw_scores[cls] / total_score if total_score > 0 else 0.0)
        for cls in DEFAULT_SCENE_CLASSES
    }
    best_env = max(normalized_scores, key=normalized_scores.get)
    best_conf = normalized_scores[best_env]

    return {
        "environment": best_env,
        "confidence": float(best_conf),
        "scores": normalized_scores,
        "matched_signals": matched_signals,
        "fallback_applied": fallback_applied,
        "fallback_reason": fallback_reason,
    }


# ----------------------------------------------------------------------------
# Helper: download a file if missing
# ----------------------------------------------------------------------------
def _ensure_downloaded(path: str, url: Optional[str], label: str) -> Tuple[bool, Optional[str]]:
    """Ensures `path` exists locally, downloading from `url` when configured."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True, None
    if not url:
        return False, f"{label} not found at {path} and no download URL is configured."

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    tmp_path = f"{path}.tmp"
    try:
        print(f"Downloading {label} from {url} ...")
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, path)
        print(f"Saved to {path}")
        return True, None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return False, f"Failed to download {label} from {url}: {exc}"


# ----------------------------------------------------------------------------
# Model loading (cached by Streamlit via st.cache_resource in app.py)
# ----------------------------------------------------------------------------
def load_yolo_model():
    ok, err = _ensure_downloaded(
        YOLO_WEIGHTS_PATH, YOLO_WEIGHTS_URL, "YOLOv8 waste detector weights"
    )
    if not ok:
        print(f"[load_yolo_model] {err}")
        return None
    try:
        from ultralytics import YOLO
        return YOLO(YOLO_WEIGHTS_PATH)
    except Exception as exc:
        print(f"[load_yolo_model] Failed to load {YOLO_WEIGHTS_PATH}: {exc}")
        return None


def _load_places365_categories(path: str) -> List[str]:
    categories: List[Tuple[int, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, idx = line.rsplit(" ", 1)
            categories.append((int(idx), _normalize_places_label(name)))
    categories.sort(key=lambda item: item[0])
    return [name for _, name in categories]


def _load_checkpoint_safely(path: str) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def load_places365_model():
    """Loads pretrained Places365 ResNet50 and its 365 category labels.

    Returns `(model, places_categories)` on success, or `(None, None)` if the
    weights or category file cannot be loaded/downloaded.
    """
    cat_ok, cat_err = _ensure_downloaded(
        PLACES365_CATEGORIES_PATH, PLACES365_CATEGORIES_URL, "Places365 category labels"
    )
    if not cat_ok:
        print(f"[load_places365_model] {cat_err}")
        return None, None

    wt_ok, wt_err = _ensure_downloaded(
        PLACES365_WEIGHTS_PATH, PLACES365_WEIGHTS_URL, "Places365 ResNet50 weights"
    )
    if not wt_ok:
        print(f"[load_places365_model] {wt_err}")
        return None, None

    try:
        categories = _load_places365_categories(PLACES365_CATEGORIES_PATH)
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(categories))

        checkpoint = _load_checkpoint_safely(PLACES365_WEIGHTS_PATH)
        state_dict = checkpoint.get("state_dict", checkpoint)
        # MIT Places365 checkpoints are saved with DataParallel ("module." prefix).
        cleaned_state_dict = {
            (k[len("module."):] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }
        model.load_state_dict(cleaned_state_dict)
        model.to(DEVICE)
        model.eval()
        return model, categories
    except Exception as exc:
        print(f"[load_places365_model] Failed to load Places365 model: {exc}")
        return None, None


def load_scene_classifier():
    """Loads the pretrained Places365 scene classifier for app.py."""
    return load_places365_model()


_SCENE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ----------------------------------------------------------------------------
# Inference functions
# ----------------------------------------------------------------------------
def detect_waste(
    yolo_model,
    image: Image.Image,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Runs YOLOv8 on the image, returning (detections, annotated_bgr_image)."""
    rgb_image = image.convert("RGB")
    if yolo_model is None:
        return [], np.array(rgb_image)[:, :, ::-1].copy()

    # Pass the PIL RGB image directly so Ultralytics converts RGB->BGR properly
    # during inference (passing np.array(pil_img) swaps R and B channels).
    results = yolo_model.predict(
        rgb_image,
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=640,
        verbose=False,
    )
    detections: List[Dict[str, Any]] = []
    r = results[0]
    if r.boxes is not None and len(r.boxes) > 0:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = r.names[cls_id]
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            detections.append({"label": label, "confidence": conf, "box": xyxy})

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    annotated = r.plot(boxes=True, labels=True, conf=True)  # numpy array, BGR
    return detections, annotated


def classify_scene(
    classifier_model,
    places_categories: Optional[List[str]],
    image: Image.Image,
    top_k: int = TOP_K_SCENES,
    use_tta: bool = True,
) -> Dict[str, Any]:
    """Runs Places365 scene recognition and maps top-k classes with `map_environment()`.

    Returns a dictionary containing:
    - `label`: final mapped environment (e.g. "beach", "park", "street", ...)
    - `confidence`: confidence in the mapped environment (0.0 - 1.0)
    - `all_probs`: mapped score dict across the 6 environments
    - `raw_top_label`: top-1 raw Places365 class name
    - `raw_top_confidence`: top-1 raw Places365 probability
    - `top_predictions`: list of top-k `(raw_label, probability)` tuples
    - `fallback_applied`: bool
    - `fallback_reason`: optional explanation when a fallback/rescue fired
    - `source`: "places365_top5" or "fallback"
    """
    if classifier_model is None or not places_categories:
        return {
            "label": "unknown",
            "confidence": 0.0,
            "all_probs": {cls: 0.0 for cls in DEFAULT_SCENE_CLASSES},
            "raw_top_label": "unavailable",
            "raw_top_confidence": 0.0,
            "top_predictions": [],
            "fallback_applied": True,
            "fallback_reason": (
                "Places365 model could not be loaded. Check internet access or place "
                "`resnet50_places365.pth.tar` and `categories_places365.txt` in `app/weights/`."
            ),
            "is_low_confidence": True,
            "source": "fallback",
        }

    rgb_image = image.convert("RGB")
    views = [rgb_image]
    if use_tta:
        views.append(ImageOps.mirror(rgb_image))

    batch = torch.stack([_SCENE_TRANSFORM(view) for view in views]).to(DEVICE)
    with torch.no_grad():
        outputs = classifier_model(batch)
        probs = torch.softmax(outputs, dim=1).mean(dim=0)

    k = min(top_k, len(places_categories))
    top_probs, top_idxs = torch.topk(probs, k=k)
    top_predictions = [
        (places_categories[int(idx)], float(prob))
        for prob, idx in zip(top_probs.cpu().tolist(), top_idxs.cpu().tolist())
    ]

    mapped = map_environment(top_predictions)
    raw_top_label, raw_top_conf = top_predictions[0]

    return {
        "label": mapped["environment"],
        "confidence": mapped["confidence"],
        "all_probs": mapped["scores"],
        "raw_top_label": raw_top_label,
        "raw_top_confidence": raw_top_conf,
        "top_predictions": top_predictions,
        "matched_signals": mapped["matched_signals"],
        "fallback_applied": mapped["fallback_applied"],
        "fallback_reason": mapped["fallback_reason"],
        "is_low_confidence": (
            mapped["environment"] == "unknown" or mapped["confidence"] < SCENE_LOW_CONF_THRESHOLD
        ),
        "source": "places365_top5",
    }


def run_full_inference(
    yolo_model,
    classifier_model,
    places_categories: Optional[List[str]],
    image: Image.Image,
    conf_threshold: float = 0.25,
    scene_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Combines YOLOv8 detection + Places365 scene mapping + recommendations."""
    detections, annotated_image = detect_waste(yolo_model, image, conf_threshold)
    scene_result = classify_scene(classifier_model, places_categories, image)

    scene_result["predicted_label"] = scene_result["label"]
    if scene_override:
        active_env = scene_override.lower().strip()
        scene_result["label"] = active_env
        scene_result["is_overridden"] = True
    else:
        active_env = scene_result["label"]
        scene_result["is_overridden"] = False

    waste_types_found = [d["label"] for d in detections]

    recommendations = []
    for d in detections:
        rec_text = get_recommendation(d["label"], active_env)
        recommendations.append({
            "waste_type": d["label"],
            "confidence": d["confidence"],
            "recommendation": rec_text,
        })

    summary = get_scene_summary(active_env, waste_types_found)

    return {
        "detections": detections,
        "annotated_image": annotated_image,
        "scene": scene_result,
        "recommendations": recommendations,
        "summary": summary,
    }
