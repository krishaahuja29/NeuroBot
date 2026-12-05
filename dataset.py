import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "processed_data"


# ============================================================
# EEG DATASET
# ============================================================

class EEGDataset(Dataset):

    def __init__(self, X_path, y_path):

        # Load NumPy arrays
        X = np.load(X_path)
        y = np.load(y_path)

        # Convert ONCE instead of converting every sample
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

        print(
            f"Loaded {X_path.name}: "
            f"{self.X.shape}"
        )

        print(
            f"Loaded {y_path.name}: "
            f"{self.y.shape}"
        )

    def __len__(self):

        return len(self.X)

    def __getitem__(self, index):

        return self.X[index], self.y[index]


# ============================================================
# CREATE DATASETS
# ============================================================

train_dataset = EEGDataset(
    DATA_DIR / "X_train.npy",
    DATA_DIR / "y_train.npy"
)

val_dataset = EEGDataset(
    DATA_DIR / "X_val.npy",
    DATA_DIR / "y_val.npy"
)

test_dataset = EEGDataset(
    DATA_DIR / "X_test.npy",
    DATA_DIR / "y_test.npy"
)


# ============================================================
# DATA LOADERS
# ============================================================

BATCH_SIZE = 32


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print("OPTIMIZED DATALOADER TEST")
    print("=" * 70)

    eeg, labels = next(
        iter(train_loader)
    )

    print(
        "EEG batch:",
        eeg.shape
    )

    print(
        "Labels:",
        labels.shape
    )

    print(
        "EEG dtype:",
        eeg.dtype
    )

    print(
        "Labels dtype:",
        labels.dtype
    )