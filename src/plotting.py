"""Shared matplotlib style for report figures (light, print-friendly)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"

# Fixed colour per model so the same model is the same colour in every figure.
MODEL_COLORS = {"scratch": "#2a78d6", "resnet50": "#eb6834", "efficientnet_b0": "#1baf7a", "resnet18": "#1baf7a"}
FALLBACK = ["#2a78d6", "#eb6834", "#1baf7a"]
GOOD, BAD = "#008300", "#d03b3b"

# Single-hue sequential ramp (light -> dark blue) for the confusion matrix.
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

MODEL_LABELS = {"scratch": "From-scratch CNN", "resnet50": "ResNet-50 (transfer)",
                "efficientnet_b0": "EfficientNet-B0 (transfer)", "resnet18": "ResNet-18 (transfer)"}


def model_color(name, i=0):
    return MODEL_COLORS.get(name, FALLBACK[i % len(FALLBACK)])


def model_label(name):
    return MODEL_LABELS.get(name, name)


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
    })
