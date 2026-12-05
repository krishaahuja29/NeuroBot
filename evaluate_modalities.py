import numpy as np
import torch

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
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
# TEST DATA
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

test_modalities = np.load(
    DATA_DIR / "modalities_test.npy",
    allow_pickle=True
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


with torch.no_grad():

    for batch_x, batch_y in test_loader:

        batch_x = batch_x.to(DEVICE)

        outputs = model(batch_x)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_labels.extend(
            batch_y.numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )


y_true = np.array(
    all_labels
)

y_pred = np.array(
    all_predictions
)


# ============================================================
# OVERALL
# ============================================================

print("\n" + "=" * 70)
print("OVERALL TEST PERFORMANCE")
print("=" * 70)

print(
    "Accuracy:",
    f"{accuracy_score(y_true, y_pred):.4f}"
)

print(
    "Macro-F1:",
    f"{f1_score(y_true, y_pred, average='macro'):.4f}"
)


# ============================================================
# MODALITY PERFORMANCE
# ============================================================

for modality in [
    "MOTOR_EXECUTION",
    "MOTOR_IMAGERY"
]:

    mask = (
        test_modalities == modality
    )

    modality_true = y_true[mask]

    modality_pred = y_pred[mask]


    accuracy = accuracy_score(
        modality_true,
        modality_pred
    )

    macro_f1 = f1_score(
        modality_true,
        modality_pred,
        average="macro"
    )


    print("\n" + "=" * 70)

    print(
        f"{modality}"
    )

    print("=" * 70)

    print(
        "Samples:",
        len(modality_true)
    )

    print(
        "Accuracy:",
        f"{accuracy:.4f}"
    )

    print(
        "Macro-F1:",
        f"{macro_f1:.4f}"
    )


    print("\nClassification report:")

    print(
        classification_report(
            modality_true,
            modality_pred,
            target_names=[
                "LEFT",
                "RIGHT",
                "REST"
            ],
            digits=4
        )
    )