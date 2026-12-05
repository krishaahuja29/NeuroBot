import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "processed_data"

X_PATH = DATA_DIR / "X.npy"
Y_PATH = DATA_DIR / "y.npy"
SUBJECTS_PATH = DATA_DIR / "subjects.npy"
MODALITIES_PATH = DATA_DIR / "modalities.npy"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING PROCESSED DATA")
print("=" * 70)

X = np.load(X_PATH)

y = np.load(Y_PATH)

subjects = np.load(
    SUBJECTS_PATH,
    allow_pickle=True
)

modalities = np.load(
    MODALITIES_PATH,
    allow_pickle=True
)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Subjects:", len(np.unique(subjects)))


# ============================================================
# GET UNIQUE SUBJECTS
# ============================================================

unique_subjects = np.unique(subjects)

print("\nTotal unique subjects:", len(unique_subjects))


# ============================================================
# TRAIN / TEMP SPLIT
#
# 85% TRAIN
# 15% TEMP
# ============================================================

train_subjects, temp_subjects = train_test_split(
    unique_subjects,
    test_size=0.15,
    random_state=42
)


# ============================================================
# VALIDATION / TEST SPLIT
#
# Split remaining 15% equally:
#
# 7.5% validation
# 7.5% test
# ============================================================

val_subjects, test_subjects = train_test_split(
    temp_subjects,
    test_size=0.50,
    random_state=42
)


# ============================================================
# PRINT SUBJECT COUNTS
# ============================================================

print("\nSUBJECT SPLIT")

print(
    "Training subjects  :",
    len(train_subjects)
)

print(
    "Validation subjects:",
    len(val_subjects)
)

print(
    "Test subjects      :",
    len(test_subjects)
)


# ============================================================
# CREATE WINDOW MASKS
# ============================================================

train_mask = np.isin(
    subjects,
    train_subjects
)

val_mask = np.isin(
    subjects,
    val_subjects
)

test_mask = np.isin(
    subjects,
    test_subjects
)


# ============================================================
# CREATE DATASETS
# ============================================================

X_train = X[train_mask]
y_train = y[train_mask]
subjects_train = subjects[train_mask]
modalities_train = modalities[train_mask]


X_val = X[val_mask]
y_val = y[val_mask]
subjects_val = subjects[val_mask]
modalities_val = modalities[val_mask]


X_test = X[test_mask]
y_test = y[test_mask]
subjects_test = subjects[test_mask]
modalities_test = modalities[test_mask]


# ============================================================
# VERIFY
# ============================================================

print("\nDATASET SIZES")

print(
    "Training  :",
    X_train.shape,
    y_train.shape
)

print(
    "Validation:",
    X_val.shape,
    y_val.shape
)

print(
    "Test      :",
    X_test.shape,
    y_test.shape
)


# ============================================================
# VERIFY SUBJECT LEAKAGE
# ============================================================

train_set = set(train_subjects)

val_set = set(val_subjects)

test_set = set(test_subjects)


print("\nSUBJECT LEAKAGE CHECK")

print(
    "Train ∩ Validation:",
    train_set.intersection(val_set)
)

print(
    "Train ∩ Test:",
    train_set.intersection(test_set)
)

print(
    "Validation ∩ Test:",
    val_set.intersection(test_set)
)


# ============================================================
# SAVE SPLITS
# ============================================================

np.save(
    DATA_DIR / "X_train.npy",
    X_train
)

np.save(
    DATA_DIR / "y_train.npy",
    y_train
)

np.save(
    DATA_DIR / "subjects_train.npy",
    subjects_train
)

np.save(
    DATA_DIR / "modalities_train.npy",
    modalities_train
)


np.save(
    DATA_DIR / "X_val.npy",
    X_val
)

np.save(
    DATA_DIR / "y_val.npy",
    y_val
)

np.save(
    DATA_DIR / "subjects_val.npy",
    subjects_val
)

np.save(
    DATA_DIR / "modalities_val.npy",
    modalities_val
)


np.save(
    DATA_DIR / "X_test.npy",
    X_test
)

np.save(
    DATA_DIR / "y_test.npy",
    y_test
)

np.save(
    DATA_DIR / "subjects_test.npy",
    subjects_test
)

np.save(
    DATA_DIR / "modalities_test.npy",
    modalities_test
)


# ============================================================
# FINAL CHECK
# ============================================================

print("\n" + "=" * 70)
print("SUBJECT-WISE SPLIT COMPLETE")
print("=" * 70)

print("All split files saved successfully.")