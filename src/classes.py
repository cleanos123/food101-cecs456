"""The 20 Food-101 classes used in this project.

Chosen so the subset contains both easy, visually distinct classes and several
groups of visually similar dishes. The similar groups are what make the error
analysis interesting (Project 4 asks us to analyze visually similar categories).
"""

# Groups of visually similar dishes (used for the within-group confusion analysis).
SIMILAR_GROUPS = {
    "beef cuts": ["steak", "filet_mignon", "prime_rib"],
    "noodle soups": ["ramen", "pho"],
    "spaghetti": ["spaghetti_bolognese", "spaghetti_carbonara"],
    "chocolate desserts": ["chocolate_cake", "chocolate_mousse"],
    "dumplings": ["dumplings", "gyoza"],
    "raw fish": ["sushi", "sashimi"],
    "breakfast griddle": ["pancakes", "waffles"],
}

# Visually distinct "control" classes.
DISTINCT = ["pizza", "hamburger", "french_fries", "ice_cream", "caesar_salad"]

# Alphabetical order = label index order (matches torchvision ImageFolder).
CLASSES = sorted([c for g in SIMILAR_GROUPS.values() for c in g] + DISTINCT)

assert len(CLASSES) == 20 and len(set(CLASSES)) == 20


def pretty(name: str) -> str:
    return name.replace("_", " ")
