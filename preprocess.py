import mne
import numpy as np
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_ROOT = PROJECT_ROOT / "NeuroBot_Dataset"

OUTPUT_DIR = PROJECT_ROOT / "processed_data_8_30"
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

SAMPLING_RATE = 160

WINDOW_SECONDS = 2

WINDOW_SAMPLES = SAMPLING_RATE * WINDOW_SECONDS

# IMPORTANT:
# 0% overlap = move forward by the complete window
STEP_SAMPLES = WINDOW_SAMPLES

# EEG frequency range we keep
LOW_CUTOFF = 8.0
HIGH_CUTOFF = 30.0


# ============================================================
# LABELS
# ============================================================

LABEL_MAP = {
    "Left": 0,
    "Right": 1,
    "Rest": 2
}


# ============================================================
# FIND ALL EDF FILES
# ============================================================

edf_files = list(DATASET_ROOT.rglob("*.edf"))

print("=" * 70)
print("NEUROBOT PREPROCESSING")
print("=" * 70)

print("Dataset:", DATASET_ROOT)
print("Total EDF files found:", len(edf_files))


# ============================================================
# STORAGE
# ============================================================

all_windows = []
all_labels = []
all_subjects = []
all_modalities = []


# ============================================================
# PROCESS EACH EDF
# ============================================================

for index, file_path in enumerate(edf_files):

    print(
        f"\n[{index + 1}/{len(edf_files)}] "
        f"Processing: {file_path.name}"
    )

    # --------------------------------------------------------
    # Determine modality
    # --------------------------------------------------------

    if "Motor_Execution" in file_path.parts:

        modality = "MOTOR_EXECUTION"

    elif "Motor_Imagery" in file_path.parts:

        modality = "MOTOR_IMAGERY"

    else:

        print("Unknown modality. Skipping.")
        continue

    # --------------------------------------------------------
    # Determine label
    # --------------------------------------------------------

    label_name = file_path.parent.name

    if label_name not in LABEL_MAP:

        print("Unknown label. Skipping.")
        continue

    label = LABEL_MAP[label_name]

    # --------------------------------------------------------
    # Determine subject
    # --------------------------------------------------------

    # Example:
    # S001_R01_Left.edf
    #
    # subject = S001

    subject = file_path.name.split("_")[0]

    # --------------------------------------------------------
    # Load EDF
    # --------------------------------------------------------

    raw = mne.io.read_raw_edf(
        file_path,
        preload=True,
        verbose=False
    )

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if raw.info["sfreq"] != SAMPLING_RATE:

        print(
            f"Unexpected sampling rate: "
            f"{raw.info['sfreq']}"
        )

        continue

    if len(raw.ch_names) != 64:

        print(
            f"Unexpected number of channels: "
            f"{len(raw.ch_names)}"
        )

        continue

    # --------------------------------------------------------
    # Filter EEG
    # --------------------------------------------------------

    raw.filter(
        l_freq=LOW_CUTOFF,
        h_freq=HIGH_CUTOFF,
        verbose=False
    )

    # --------------------------------------------------------
    # Get EEG data
    #
    # reject_by_annotation="omit"
    # removes the BAD_ACQ_SKIP region.
    # --------------------------------------------------------

    data = raw.get_data(
        reject_by_annotation="omit"
    )

    # --------------------------------------------------------
    # Channel-wise normalization
    # --------------------------------------------------------

    mean = np.mean(
        data,
        axis=1,
        keepdims=True
    )

    std = np.std(
        data,
        axis=1,
        keepdims=True
    )

    # Prevent division by zero
    std[std == 0] = 1

    data = (data - mean) / std

    # --------------------------------------------------------
    # 2-SECOND NON-OVERLAPPING WINDOWING
    # --------------------------------------------------------

    n_samples = data.shape[1]

    windows_from_file = 0

    for start in range(
        0,
        n_samples - WINDOW_SAMPLES + 1,
        STEP_SAMPLES
    ):

        end = start + WINDOW_SAMPLES

        window = data[:, start:end]

        # Safety check
        if window.shape != (64, 320):
            continue

        all_windows.append(
            window.astype(np.float32)
        )

        all_labels.append(label)

        all_subjects.append(subject)

        all_modalities.append(modality)

        windows_from_file += 1

    print(
        f"  Subject  : {subject}"
    )

    print(
        f"  Modality : {modality}"
    )

    print(
        f"  Label    : {label_name}"
    )

    print(
        f"  Windows  : {windows_from_file}"
    )


# ============================================================
# CONVERT TO NUMPY ARRAYS
# ============================================================

X = np.array(
    all_windows,
    dtype=np.float32
)

y = np.array(
    all_labels,
    dtype=np.int64
)

subjects = np.array(
    all_subjects
)

modalities = np.array(
    all_modalities
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("PREPROCESSING COMPLETE")
print("=" * 70)

print("X shape        :", X.shape)
print("y shape        :", y.shape)
print("subjects shape :", subjects.shape)
print("modalities     :", modalities.shape)


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

print("\nLABEL DISTRIBUTION")

for label_name, label_value in LABEL_MAP.items():

    count = np.sum(
        y == label_value
    )

    print(
        f"{label_name:>5}: {count}"
    )


# ============================================================
# MODALITY DISTRIBUTION
# ============================================================

print("\nMODALITY DISTRIBUTION")

unique_modalities, counts = np.unique(
    modalities,
    return_counts=True
)

for modality, count in zip(
    unique_modalities,
    counts
):

    print(
        f"{modality}: {count}"
    )


# ============================================================
# SUBJECT INFORMATION
# ============================================================

unique_subjects = np.unique(
    subjects
)

print(
    "\nUnique subjects:",
    len(unique_subjects)
)


# ============================================================
# DATA TYPE / RANGE CHECK
# ============================================================

print("\nDATA CHECK")

print(
    "Data type:",
    X.dtype
)

print(
    "Minimum:",
    X.min()
)

print(
    "Maximum:",
    X.max()
)

print(
    "Mean:",
    X.mean()
)

print(
    "Std:",
    X.std()
)


# ============================================================
# SAVE
# ============================================================

np.save(
    OUTPUT_DIR / "X.npy",
    X
)

np.save(
    OUTPUT_DIR / "y.npy",
    y
)

np.save(
    OUTPUT_DIR / "subjects.npy",
    subjects
)

np.save(
    OUTPUT_DIR / "modalities.npy",
    modalities
)


print("\nSAVED FILES")

print(
    OUTPUT_DIR / "X.npy"
)

print(
    OUTPUT_DIR / "y.npy"
)

print(
    OUTPUT_DIR / "subjects.npy"
)

print(
    OUTPUT_DIR / "modalities.npy"
)

print("\nDone.")