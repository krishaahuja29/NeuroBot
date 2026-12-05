import numpy as np
import torch

from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from pathlib import Path

from dataset import EEGDataset
from model import CNNTransformer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "processed_data"

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)


# ============================================================
# TRAINING PARAMETERS
# ============================================================

BATCH_SIZE = 32

EPOCHS = 50

EARLY_STOPPING_PATIENCE = 6

LEARNING_RATE = 0.0001

WEIGHT_DECAY = 0.0001


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# PRINT CONFIGURATION
# ============================================================

print("=" * 70)
print("NEUROBOT TRAINING")
print("=" * 70)

print("Device:", DEVICE)
print("Batch size:", BATCH_SIZE)
print("Maximum epochs:", EPOCHS)
print("Early stopping patience:", EARLY_STOPPING_PATIENCE)
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)


# ============================================================
# DATASETS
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


print("\nDataset sizes:")
print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Testing:", len(test_dataset))


# ============================================================
# DATALOADERS
# ============================================================

# ============================================================
# BALANCED SAMPLING
# ============================================================

y_train = np.load(DATA_DIR / "y_train.npy")

class_counts = np.bincount(y_train)

print("\nOriginal training class distribution:")
print("LEFT:", class_counts[0])
print("RIGHT:", class_counts[1])
print("REST:", class_counts[2])

# Calculate inverse-frequency weights
class_weights_sampler = 1.0 / class_counts

# Assign weight to each training sample
sample_weights = class_weights_sampler[y_train]

sample_weights = torch.as_tensor(
    sample_weights,
    dtype=torch.double
)

# Create balanced sampler
train_sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=train_sampler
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

print("\nBalanced sampling enabled.")


# ============================================================
# MODEL
# ============================================================

model = CNNTransformer(
    num_classes=3,
    d_model=128,
    num_heads=8,
    num_layers=2
)

model = model.to(DEVICE)

print("\nModel:")
print(model)


# ============================================================
# CLASS WEIGHTS
# ============================================================

# class_weights = torch.tensor(
#     [
#         1.3426,   # LEFT
#         1.3542,   # RIGHT
#         0.6593    # REST
#     ],
#     dtype=torch.float32
# ).to(DEVICE)


# ============================================================
# LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0

    all_predictions = []

    all_labels = []

    for batch_x, batch_y in train_loader:

        batch_x = batch_x.to(DEVICE)

        batch_y = batch_y.to(DEVICE)

        # Clear gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(batch_x)

        # Calculate loss
        loss = criterion(
            outputs,
            batch_y
        )

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        # Accumulate loss
        running_loss += (
            loss.item() *
            batch_x.size(0)
        )

        # Predictions
        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        all_labels.extend(
            batch_y.detach().cpu().numpy()
        )

    epoch_loss = (
        running_loss /
        len(train_dataset)
    )

    epoch_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    epoch_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        epoch_loss,
        epoch_accuracy,
        epoch_f1
    )


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(loader, dataset):

    model.eval()

    running_loss = 0.0

    all_predictions = []

    all_labels = []

    with torch.no_grad():

        for batch_x, batch_y in loader:

            batch_x = batch_x.to(DEVICE)

            batch_y = batch_y.to(DEVICE)

            outputs = model(batch_x)

            loss = criterion(
                outputs,
                batch_y
            )

            running_loss += (
                loss.item() *
                batch_x.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                batch_y.cpu().numpy()
            )

    loss_value = (
        running_loss /
        len(dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        loss_value,
        accuracy,
        macro_f1,
        all_labels,
        all_predictions
    )


# ============================================================
# TRAINING LOOP WITH EARLY STOPPING
# ============================================================

best_val_f1 = -1.0

best_epoch = 0

epochs_without_improvement = 0

checkpoint_path = MODEL_DIR / "best_model_balanced.pth"


print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)


for epoch in range(1, EPOCHS + 1):

    print(
        f"\nEpoch {epoch}/{EPOCHS}"
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    train_loss, train_acc, train_f1 = (
        train_one_epoch()
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    (
        val_loss,
        val_acc,
        val_f1,
        _,
        _
    ) = evaluate(
        val_loader,
        val_dataset
    )

    # --------------------------------------------------------
    # LEARNING RATE SCHEDULER
    # --------------------------------------------------------

    scheduler.step(val_f1)

    # --------------------------------------------------------
    # PRINT METRICS
    # --------------------------------------------------------

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"Train Loss:      {train_loss:.4f}")
    print(f"Train Accuracy:  {train_acc:.4f}")
    print(f"Train Macro-F1:  {train_f1:.4f}")

    print(f"Val Loss:        {val_loss:.4f}")
    print(f"Val Accuracy:    {val_acc:.4f}")
    print(f"Val Macro-F1:    {val_f1:.4f}")

    print(f"Learning Rate:   {current_lr:.6f}")

    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        best_epoch = epoch

        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": val_f1,
                "val_accuracy": val_acc,
                "val_loss": val_loss
            },
            checkpoint_path
        )

        print("\n✓ Best model saved.")

    else:

        epochs_without_improvement += 1

        print(
            "\nNo validation Macro-F1 improvement:",
            epochs_without_improvement,
            "/",
            EARLY_STOPPING_PATIENCE
        )

    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print("\n" + "=" * 70)
        print("EARLY STOPPING TRIGGERED")
        print("=" * 70)

        print(
            "Validation Macro-F1 did not improve for",
            EARLY_STOPPING_PATIENCE,
            "consecutive epochs."
        )

        break


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)

if not checkpoint_path.exists():

    raise FileNotFoundError(
        "Best model checkpoint was not created."
    )

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print("Best epoch:", checkpoint["epoch"])

print(
    "Best validation Macro-F1:",
    f"{checkpoint['val_f1']:.4f}"
)

print(
    "Best validation accuracy:",
    f"{checkpoint['val_accuracy']:.4f}"
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST SET EVALUATION")
print("=" * 70)

(
    test_loss,
    test_accuracy,
    test_f1,
    test_labels,
    test_predictions
) = evaluate(
    test_loader,
    test_dataset
)


print(f"\nTest Loss:      {test_loss:.4f}")

print(f"Test Accuracy:  {test_accuracy:.4f}")

print(f"Test Macro-F1:  {test_f1:.4f}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        test_labels,
        test_predictions,
        labels=[0, 1, 2],
        target_names=[
            "LEFT",
            "RIGHT",
            "REST"
        ],
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    test_labels,
    test_predictions,
    labels=[0, 1, 2]
)

print("\nLabels: LEFT, RIGHT, REST\n")

print(cm)


# ============================================================
# TRAINING SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("NEUROBOT TRAINING COMPLETED")
print("=" * 70)

print("Best epoch:", best_epoch)

print(f"Best validation Macro-F1: {best_val_f1:.4f}")

print(f"Final test accuracy: {test_accuracy:.4f}")

print(f"Final test Macro-F1: {test_f1:.4f}")

print("Best model saved at:", checkpoint_path)

print("\nTraining complete.")