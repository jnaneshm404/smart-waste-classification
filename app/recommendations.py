"""
PHASE 4 (part 1) — The Rulebook
================================
This file is deliberately simple: a nested dictionary that maps
(waste_type, environment) -> a short recommendation string.

Why a dictionary and not another AI model? Because "what should you do with
plastic on a beach" is domain knowledge / policy, not something we need a
neural network to learn -- a lookup table is faster, more transparent, and
easy for your report to explain and for a professor to verify.

You can freely edit the text below to match your local municipal waste rules.
"""

from typing import Optional

WASTE_CLASSES = ["plastic", "paper", "glass", "metal", "cardboard", "organic"]
ENVIRONMENT_CLASSES = ["beach", "street", "park", "home", "market", "industrial_area"]

# General advice, used whenever we don't have a more specific (waste, environment) rule
GENERAL_ADVICE = {
    "plastic": "Recyclable. Rinse if dirty and place in the plastics recycling bin.",
    "paper": "Recyclable. Keep dry and place in the paper recycling bin.",
    "glass": "Recyclable but fragile. Place carefully in the glass recycling bin; do not break.",
    "metal": "Recyclable and valuable. Place in the metal/scrap recycling bin.",
    "cardboard": "Recyclable. Flatten boxes and place in the cardboard recycling bin.",
    "organic": "Biodegradable. Place in the organic/compost bin, away from recyclables.",
}

# Fine-grained, context-aware rules: (waste, environment) -> advice
RULES = {
    ("plastic", "beach"): (
        "Marine litter risk. Collect immediately -- plastic near coastlines can wash "
        "into the ocean and harm marine life. Dispose in the nearest recycling bin, "
        "not a general beach trash can if avoidable."
    ),
    ("plastic", "street"): (
        "Street litter. Pick up if safe to do so and place in a public recycling bin. "
        "Loose plastic on streets often ends up in storm drains and waterways."
    ),
    ("plastic", "park"): (
        "Keep green spaces clean. Dispose in the park's recycling bin; plastic can be "
        "mistaken for food by animals and birds."
    ),
    ("plastic", "market"): (
        "High-volume area. Encourage the market to switch single-use plastic packaging "
        "to reusable/biodegradable alternatives; segregate at source into recycling."
    ),
    ("plastic", "industrial_area"): (
        "Check if this is industrial-grade plastic (may require specialized recycling "
        "facilities). Do not mix with household plastic recycling if contaminated."
    ),
    ("plastic", "home"): GENERAL_ADVICE["plastic"],

    ("glass", "beach"): (
        "Safety hazard on sand/bare feet. Handle carefully, wrap in cloth/paper before "
        "disposal, and place in a glass recycling point -- do not leave on the beach."
    ),
    ("glass", "street"): (
        "Broken glass is a public safety hazard. Report to municipal cleaning services "
        "if broken; otherwise recycle in a glass bin."
    ),
    ("glass", "park"): (
        "Remove promptly -- risk to children and pets. Recycle in glass bin."
    ),
    ("glass", "market"): GENERAL_ADVICE["glass"],
    ("glass", "industrial_area"): (
        "May be industrial glass (different composition from container glass). "
        "Confirm with facility guidelines before mixing with regular glass recycling."
    ),
    ("glass", "home"): GENERAL_ADVICE["glass"],

    ("organic", "beach"): (
        "Compostable but can attract pests on beaches. Dispose in a covered organic "
        "waste bin, not left in the open."
    ),
    ("organic", "street"): (
        "Street food waste can attract stray animals/pests. Move to a covered compost "
        "or municipal organic bin promptly."
    ),
    ("organic", "park"): (
        "Fine to compost on-site if the park has a compost facility; otherwise use "
        "the organic waste bin. Do not leave loose food waste for wildlife to find."
    ),
    ("organic", "market"): (
        "Markets generate high volumes of organic waste (vegetable/fruit scraps) -- "
        "ideal candidate for a dedicated composting program."
    ),
    ("organic", "industrial_area"): GENERAL_ADVICE["organic"],
    ("organic", "home"): (
        "Great candidate for home composting -- turns into fertilizer for plants."
    ),

    ("metal", "industrial_area"): (
        "Likely scrap metal. High recycling value -- take to a scrap metal dealer or "
        "industrial recycling facility rather than a general bin."
    ),
    ("metal", "beach"): (
        "Can rust and harm wildlife. Remove and recycle at a metal recycling point."
    ),
    ("metal", "street"): GENERAL_ADVICE["metal"],
    ("metal", "park"): GENERAL_ADVICE["metal"],
    ("metal", "market"): GENERAL_ADVICE["metal"],
    ("metal", "home"): GENERAL_ADVICE["metal"],

    ("cardboard", "market"): (
        "Markets produce large amounts of cardboard packaging -- flatten and bundle "
        "for bulk recycling pickup."
    ),
    ("cardboard", "industrial_area"): (
        "Often bulk industrial packaging. Flatten and bale for commercial recycling."
    ),
    ("cardboard", "street"): GENERAL_ADVICE["cardboard"],
    ("cardboard", "park"): GENERAL_ADVICE["cardboard"],
    ("cardboard", "beach"): (
        "Wet cardboard cannot be recycled -- if soaked by sea water/rain, dispose as "
        "general waste; if dry, recycle normally."
    ),
    ("cardboard", "home"): GENERAL_ADVICE["cardboard"],

    ("paper", "market"): GENERAL_ADVICE["paper"],
    ("paper", "street"): GENERAL_ADVICE["paper"],
    ("paper", "park"): GENERAL_ADVICE["paper"],
    ("paper", "industrial_area"): GENERAL_ADVICE["paper"],
    ("paper", "beach"): (
        "Wet paper cannot be recycled. If dry, recycle; if wet from sea/rain, dispose "
        "as general waste."
    ),
    ("paper", "home"): GENERAL_ADVICE["paper"],
}


def get_recommendation(waste_type: str, environment: str) -> str:
    """
    Look up the recommendation for a given (waste_type, environment) pair.
    Falls back to general advice for that waste type if no specific rule exists,
    and to a safe default message if the waste type itself is unrecognized.
    """
    waste_type = waste_type.lower().strip()
    environment = environment.lower().strip()

    if (waste_type, environment) in RULES:
        return RULES[(waste_type, environment)]

    if waste_type in GENERAL_ADVICE:
        return GENERAL_ADVICE[waste_type]

    return "No specific recommendation available. Please dispose of responsibly."


def get_scene_summary(environment: str, waste_types_found: list) -> Optional[str]:
    """
    A one-line overall summary shown at the top of the results, e.g.
    'Beach scene with plastic and glass detected -- coastal cleanup priority.'
    """
    env = (environment or "unknown").lower().strip()
    env_label = "Unrecognized" if env == "unknown" else env.replace("_", " ").title()

    if not waste_types_found:
        if env == "unknown":
            return "No waste detected in this image. Select an environment if you want context-specific tips."
        return f"No waste detected in this {env_label.lower()} scene. Looks clean!"

    counts = {}
    for w in waste_types_found:
        counts[w] = counts.get(w, 0) + 1
    items = ", ".join(
        f"{count} {w}" if count > 1 else w
        for w, count in sorted(counts.items())
    )

    priority_note = ""
    if env == "beach" and "plastic" in waste_types_found:
        priority_note = " Coastal plastic pollution is a high-priority cleanup item."
    elif env == "industrial_area" and "metal" in waste_types_found:
        priority_note = " Consider industrial scrap recycling channels."
    elif env == "market" and ("organic" in waste_types_found or "cardboard" in waste_types_found):
        priority_note = " High-volume waste stream -- consider a dedicated collection program."
    elif env == "street" and "glass" in waste_types_found:
        priority_note = " Broken glass poses a public safety risk -- handle carefully."

    if env == "unknown":
        return f"Detected {items} (general disposal advice shown; environment could not be confidently identified)."

    return f"{env_label} scene with {items} detected.{priority_note}"
