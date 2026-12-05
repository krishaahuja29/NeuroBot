import numpy as np
import torch
from pathlib import Path


# ============================================================
# PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "processed_data"


# ============================================================
# LOAD TRAINING LABELS
# ============================================================

y_train = np.load(
    DATA_DIR / "y_train.npy"
)


# ============================================================
# CLASS COUNTS
# ============================================================

classes, counts = np.unique(
    y_train,
    return_counts=True
)


print("=" * 70)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 70)


class_names = {
    0: "LEFT",
    1: "RIGHT",
    2: "REST"
}


for class_id, count in zip(
    classes,
    counts
):

    print(
        f"{class_names[class_id]:>5}: {count}"
    )


# ============================================================
# CALCULATE CLASS WEIGHTS
# ============================================================

total_samples = len(y_train)

num_classes = len(classes)


weights = total_samples / (
    num_classes * counts
)


print("\nCLASS WEIGHTS")

for class_id, weight in zip(
    classes,
    weights
):

    print(
        f"{class_names[class_id]:>5}: {weight:.4f}"
    )


# ============================================================
# CONVERT TO PYTORCH TENSOR
# ============================================================

class_weights = torch.tensor(
    weights,
    dtype=torch.float32
)


print("\nPyTorch class weights:")

print(class_weights)


# ============================================================
# VERIFY
# ============================================================

print("\n" + "=" * 70)
print("TRAINING SETUP READY")
print("=" * 70)