import numpy as np
import torch

from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

from pathlib import Path

from dataset import EEGDataset
from model import CNNTransformer


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "processed_data"

MODEL_DIR = PROJECT_ROOT / "models"


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# TEST DATASET
# ============================================================

test_dataset = EEGDataset(
    DATA_DIR / "X_test.npy",
    DATA_DIR / "y_test.npy"
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


# ============================================================
# MODEL
# ============================================================

model = CNNTransformer(
    num_classes=3,
    d_model=128,
    num_heads=8,
    num_layers=2
)

checkpoint = torch.load(
    MODEL_DIR / "best_model.pth",
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)

model.eval()


# ============================================================
# PREDICTIONS
# ============================================================

all_labels = []

all_predictions = []

all_probabilities = []


with torch.no_grad():

    for batch_x, batch_y in test_loader:

        batch_x = batch_x.to(DEVICE)

        outputs = model(batch_x)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        all_labels.extend(
            batch_y.numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


# ============================================================
# CONVERT TO NUMPY
# ============================================================

y_true = np.array(
    all_labels
)

y_pred = np.array(
    all_predictions
)

probabilities = np.array(
    all_probabilities
)


# ============================================================
# BASIC METRICS
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro"
)


print("\n" + "=" * 70)
print("NEUROBOT TEST EVALUATION")
print("=" * 70)

print(
    f"Test Accuracy : {accuracy:.4f}"
)

print(
    f"Test Macro-F1 : {macro_f1:.4f}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "LEFT",
            "RIGHT",
            "REST"
        ],
        digits=4
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)


print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(
    "Rows    = Actual"
)

print(
    "Columns = Predicted"
)

print()

print(
    "          LEFT  RIGHT  REST"
)

for i, row in enumerate(cm):

    print(
        f"{['LEFT ', 'RIGHT', 'REST '][i]}     "
        f"{row[0]:5d} "
        f"{row[1]:6d} "
        f"{row[2]:5d}"
    )


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION DISTRIBUTION")
print("=" * 70)

for class_id, name in enumerate(
    ["LEFT", "RIGHT", "REST"]
):

    count = np.sum(
        y_pred == class_id
    )

    percentage = (
        count / len(y_pred)
    ) * 100

    print(
        f"{name:>5}: "
        f"{count:4d} "
        f"({percentage:.2f}%)"
    )


# ============================================================
# TRUE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("TRUE TEST DISTRIBUTION")
print("=" * 70)

for class_id, name in enumerate(
    ["LEFT", "RIGHT", "REST"]
):

    count = np.sum(
        y_true == class_id
    )

    percentage = (
        count / len(y_true)
    ) * 100

    print(
        f"{name:>5}: "
        f"{count:4d} "
        f"({percentage:.2f}%)"
    )


# ============================================================
# CONFIDENCE
# ============================================================

confidence = np.max(
    probabilities,
    axis=1
)

print("\n" + "=" * 70)
print("CONFIDENCE")
print("=" * 70)

print(
    f"Mean confidence: "
    f"{confidence.mean():.4f}"
)

print(
    f"Min confidence : "
    f"{confidence.min():.4f}"
)

print(
    f"Max confidence : "
    f"{confidence.max():.4f}"
)