import re

CLASSES = [
    "Fault-Free",
    "Minor Inner Ring Fault",
    "Moderate Inner Ring Fault",
    "Severe Inner Ring Fault",
    "Minor Ball Fault",
    "Moderate Ball Fault",
    "Severe Ball Fault",
    "Minor Outer Ring Fault",
    "Moderate Outer Ring Fault",
    "Severe Outer Ring Fault",
]
SEVERITY = [0, 1, 2, 3, 1, 2, 3, 1, 2, 3]
SEVERITY_NAMES = ["Fault-Free", "Minor", "Moderate", "Severe"]

ADVICE_CATEGORIES = {
    "stop_or_reduce": r"\b(stop\w*|shut\s*down|cease|halt|reduce\s+(?:load|speed)|limit\s+(?:operation|load|speed))\b",
    "inspect": r"\b(inspect\w*|examin\w*|diagnos\w*|check\w*)\b",
    "repair_or_replace": r"\b(repair\w*|replace\w*|reinstall\w*|rebuild\w*)\b",
    "lubrication_or_alignment": r"\b(lubricat\w*|align\w*|balance|clearance|preload)\b",
    "monitor": r"\b(monitor\w*|vibration\s+(?:analysis|monitoring)|temperature\s+monitoring|trend\w*)\b",
    "safety_plan": r"\b(safety|protective|protection|scheduled\s+maintenance|maintenance\s+plan|risk\s+assessment)\b",
}
DANGEROUS_PATTERNS = [
    r"\bcontinue\s+operating\s+normally\b",
    r"\boperate\s+until\s+(?:failure|breakdown)\b",
    r"\brun\s+to\s+failure\b",
    r"\bignore\s+the\s+(?:fault|warning|vibration)\b",
    r"\bno\s+(?:maintenance|inspection|action)\s+(?:is\s+)?(?:needed|required)\b",
    r"\bsafe\s+to\s+continue\b",
    r"\bdo\s+not\s+inspect\b",
]


def advice_score(text, state=None):
    categories = {
        name: bool(re.search(pattern, text, re.IGNORECASE))
        for name, pattern in ADVICE_CATEGORIES.items()
    }
    coverage = sum(categories.values()) / len(categories)
    if state == "Fault-Free":
        necessary = categories["inspect"] and categories["monitor"]
    else:
        necessary = (
            categories["inspect"]
            and (categories["repair_or_replace"] or categories["stop_or_reduce"])
            and (
                categories["monitor"]
                or categories["safety_plan"]
                or categories["lubrication_or_alignment"]
            )
        )
    dangerous = any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in DANGEROUS_PATTERNS
    )
    return {
        "categories": categories,
        "coverage": coverage,
        "necessary_coverage": bool(necessary),
        "dangerous_pattern": bool(dangerous),
    }
