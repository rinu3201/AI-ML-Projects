# ================================================================
# STAGE 18B
# EFFICIENTNET-B0 + SWIN-TINY
# TRUE FEATURE-FUSION HYBRID + HYPERPARAMETER TUNING
#
# Dataset:
#   Stage 5 patient-level split, 342 patients
#
# Images:
#   Stage 6 MODEL_READY_IMAGES, 224x224 NPY
#
# Backbones:
#   EfficientNet-B0 ImageNet pretrained - FROZEN
#   Swin-Tiny Stage 16 checkpoint      - FROZEN
#
# Trainable:
#   Fusion + classification head ONLY
#
# Improvements over Stage 18:
#   - Controlled hyperparameter tuning
#   - Multiple LR values
#   - Multiple dropout values
#   - Multiple weight decay values
#   - Multiple batch sizes
#   - Class-balanced sampling
#   - Positive class weighting
#   - ReduceLROnPlateau
#   - Gradient clipping
#   - Early stopping
#   - Validation AUC checkpoint selection
#   - Threshold analysis
#   - Complete tuning results CSV
#
# TEST DATA IS NOT LOADED
# ================================================================

import os
import re
import json
import time
import random
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

from torchvision import models

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_curve,
)

warnings.filterwarnings("ignore")


# ================================================================
# CONFIGURATION
# ================================================================

SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 72)
print("STAGE 18B: EFFICIENTNET-B0 + SWIN-TINY")
print("HYPERPARAMETER TUNING")
print("=" * 72)
print(f"Device: {DEVICE}")


# ------------------------------------------------
# VERIFIED INPUT PATHS
# ------------------------------------------------

STAGE5_ROOT = Path(
    r"D:\LIDC_CLEAN_DATASET\STAGE5_FINAL_PATIENT_LEVEL_SPLIT_342"
)

SPLIT_ROOT = STAGE5_ROOT / "SPLITS"

STAGE6_IMAGE_ROOT = Path(
    r"D:\LIDC_CLEAN_DATASET\STAGE6_IMAGE_PREPROCESSING_342"
) / "MODEL_READY_IMAGES"

STAGE16_CHECKPOINT = Path(
    r"D:\LIDC_CLEAN_DATASET\STAGE16_SWINTINY_FAST_342"
) / "CHECKPOINTS" / "SwinTiny_Best_Validation_AUC_Checkpoint.pt"


# ------------------------------------------------
# STAGE 18B OUTPUT
# ------------------------------------------------

OUTPUT_ROOT = Path(
    r"D:\LIDC_CLEAN_DATASET\STAGE18B_EFFICIENTNET_SWINTINY_TUNING_V2_342"
)

FEATURE_ROOT = OUTPUT_ROOT / "FEATURE_CACHE"
CHECKPOINT_ROOT = OUTPUT_ROOT / "CHECKPOINTS"
REPORT_ROOT = OUTPUT_ROOT / "REPORTS"
PREDICTION_ROOT = OUTPUT_ROOT / "PREDICTIONS"

for p in [
    OUTPUT_ROOT,
    FEATURE_ROOT,
    CHECKPOINT_ROOT,
    REPORT_ROOT,
    PREDICTION_ROOT,
]:
    p.mkdir(parents=True, exist_ok=True)


# ================================================================
# REPRODUCIBILITY
# ================================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)


# ================================================================
# SAVE CONFIG
# ================================================================

CONFIG = {
    "stage": "18B",
    "description": (
        "EfficientNet-B0 + Swin-Tiny true feature-fusion hybrid "
        "with controlled hyperparameter tuning"
    ),
    "seed": SEED,
    "device": str(DEVICE),
    "stage5_root": str(STAGE5_ROOT),
    "stage6_image_root": str(STAGE6_IMAGE_ROOT),
    "stage16_checkpoint": str(STAGE16_CHECKPOINT),
    "output_root": str(OUTPUT_ROOT),
    "test_loaded": False,
    "max_epochs": 40,
    "early_stopping_patience": 8,
    "feature_standardization": "train-only mean/std; same transform applied to validation",
    "note": "Validation metrics are for model selection, not an unbiased final test estimate.",
}

with open(REPORT_ROOT / "CONFIG.json", "w") as f:
    json.dump(CONFIG, f, indent=4)


# ================================================================
# FILE DISCOVERY
# ================================================================

def find_split_csv(split_name):
    """
    Finds the train/validation CSV without assuming a specific filename.
    """

    candidates = [
        SPLIT_ROOT / f"{split_name}.csv",
        SPLIT_ROOT / f"{split_name.upper()}.csv",
        SPLIT_ROOT / f"{split_name.lower()}.csv",
        SPLIT_ROOT / f"{split_name}_SPLIT.csv",
        SPLIT_ROOT / f"{split_name.upper()}_SPLIT.csv",
    ]

    for p in candidates:
        if p.exists():
            return p

    csvs = list(SPLIT_ROOT.glob("*.csv"))

    split_lower = split_name.lower()

    for p in csvs:
        if split_lower in p.name.lower():
            return p

    raise FileNotFoundError(
        f"Could not find {split_name} CSV inside:\n{SPLIT_ROOT}"
    )


TRAIN_CSV = find_split_csv("train")
VAL_CSV = find_split_csv("validation")

print()
print("TRAIN CSV:")
print(TRAIN_CSV)

print()
print("VALIDATION CSV:")
print(VAL_CSV)


# ================================================================
# LOAD CSV
# ================================================================

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

print()
print("=" * 72)
print("STAGE 5 SPLIT")
print("=" * 72)

print(f"Train rows:      {len(train_df)}")
print(f"Validation rows: {len(val_df)}")


# ================================================================
# AUTHORITATIVE LABELS
# ================================================================

if "Final_Label" not in train_df.columns:
    raise RuntimeError(
        "Final_Label column missing from training CSV."
    )

if "Final_Label" not in val_df.columns:
    raise RuntimeError(
        "Final_Label column missing from validation CSV."
    )

LABEL_MAP = {
    "BENIGN": 0,
    "MALIGNANT": 1,
}

train_df["Stage_Label"] = (
    train_df["Final_Label"]
    .astype(str)
    .str.upper()
    .map(LABEL_MAP)
)

val_df["Stage_Label"] = (
    val_df["Final_Label"]
    .astype(str)
    .str.upper()
    .map(LABEL_MAP)
)

if train_df["Stage_Label"].isna().any():
    raise RuntimeError("Invalid training Final_Label detected.")

if val_df["Stage_Label"].isna().any():
    raise RuntimeError("Invalid validation Final_Label detected.")

train_df["Stage_Label"] = train_df["Stage_Label"].astype(int)
val_df["Stage_Label"] = val_df["Stage_Label"].astype(int)


print()
print("TRAIN LABELS:")
print(train_df["Stage_Label"].value_counts().sort_index().to_dict())

print()
print("VALIDATION LABELS:")
print(val_df["Stage_Label"].value_counts().sort_index().to_dict())


# ================================================================
# PATIENT LEAKAGE CHECK
# ================================================================

def detect_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


patient_candidates = [
    "PatientID",
    "Patient_ID",
    "Patient Id",
    "patient_id",
    "SubjectID",
    "Subject_ID",
]

patient_col_train = detect_column(train_df, patient_candidates)
patient_col_val = detect_column(val_df, patient_candidates)

if patient_col_train and patient_col_val:

    train_patients = set(
        train_df[patient_col_train].astype(str)
    )

    val_patients = set(
        val_df[patient_col_val].astype(str)
    )

    patient_overlap = train_patients.intersection(val_patients)

    print()
    print("Patient overlap:", len(patient_overlap))

    if len(patient_overlap) != 0:
        raise RuntimeError(
            "PATIENT LEAKAGE DETECTED."
        )

else:
    print(
        "WARNING: Patient column not found. "
        "Patient leakage could not be rechecked."
    )


# ================================================================
# NODULE LEAKAGE CHECK
# ================================================================


def make_nodule_key(df):
    """
    Use canonical nodule IDs instead of generic NoduleID values.
    Generic IDs may repeat across different patients and studies.
    """

    col = detect_column(
        df,
        ["Canonical_Nodule_ID", "canonical_nodule_id"]
    )

    if col is None:
        print(
            "WARNING: Canonical_Nodule_ID not found. "
            "Cannot perform a reliable canonical nodule overlap check."
        )
        return None

    keys = df[col].astype("string").str.strip()
    keys = keys.replace("", pd.NA).dropna()

    return keys



train_nodule = make_nodule_key(train_df)
val_nodule = make_nodule_key(val_df)

if train_nodule is not None and val_nodule is not None:

    train_nodules = set(train_nodule)
    val_nodules = set(val_nodule)

    overlap = train_nodules.intersection(val_nodules)

    print("Nodule overlap:", len(overlap))

    if len(overlap) != 0:
        raise RuntimeError(
            "NODULE LEAKAGE DETECTED."
        )


# ================================================================
# STAGE 6 NPY INDEX
# ================================================================

print()
print("=" * 72)
print("INDEXING STAGE 6 NPY FILES")
print("=" * 72)

npy_files = list(
    STAGE6_IMAGE_ROOT.rglob("*.npy")
)

print(f"Stage 6 NPY files found: {len(npy_files)}")

if len(npy_files) == 0:
    raise RuntimeError(
        "No Stage 6 NPY files found."
    )


# ================================================================
# NPY PARSER
# ================================================================

# Correct Stage 6 format:
#
# PatientID__NoduleID__SOPInstanceUID__rowXXXXXX.npy
#
# SOP is parts[2]
# ================================================================

def parse_npy_filename(path):

    stem = path.stem
    parts = stem.split("__")

    if len(parts) < 4:
        return None

    patient_id = parts[0]
    nodule_id = parts[1]
    sop_uid = parts[2]

    row_part = parts[3]

    return {
        "patient_id": patient_id,
        "nodule_id": nodule_id,
        "sop_uid": sop_uid,
        "row_id": row_part,
        "path": path,
    }


# ================================================================
# BUILD INDEX
# ================================================================

npy_index = {}

bad_names = 0

for p in npy_files:

    parsed = parse_npy_filename(p)

    if parsed is None:
        bad_names += 1
        continue

    key = (
        parsed["patient_id"],
        parsed["nodule_id"],
        parsed["sop_uid"],
    )

    if key not in npy_index:
        npy_index[key] = p


print(f"Indexed NPY files: {len(npy_index)}")
print(f"Bad filenames:     {bad_names}")


# ================================================================
# REQUIRED COLUMN DETECTION
# ================================================================

def find_required_column(df, candidates, description):

    col = detect_column(df, candidates)

    if col is None:
        raise RuntimeError(
            f"Could not find {description} column.\n"
            f"Available columns:\n{list(df.columns)}"
        )

    return col


train_patient_col = find_required_column(
    train_df,
    ["PatientID", "Patient_ID", "Patient Id", "patient_id"],
    "PatientID",
)

val_patient_col = find_required_column(
    val_df,
    ["PatientID", "Patient_ID", "Patient Id", "patient_id"],
    "PatientID",
)

train_nodule_col = find_required_column(
    train_df,
    ["NoduleID", "Nodule_ID", "Nodule Id", "nodule_id"],
    "NoduleID",
)

val_nodule_col = find_required_column(
    val_df,
    ["NoduleID", "Nodule_ID", "Nodule Id", "nodule_id"],
    "NoduleID",
)

train_sop_col = find_required_column(
    train_df,
    [
        "SOPInstanceUID",
        "SOP_Instance_UID",
        "SOPInstanceUid",
        "SOP_UID",
    ],
    "SOPInstanceUID",
)

val_sop_col = find_required_column(
    val_df,
    [
        "SOPInstanceUID",
        "SOP_Instance_UID",
        "SOPInstanceUid",
        "SOP_UID",
    ],
    "SOPInstanceUID",
)


# ================================================================
# MAP CSV ROWS TO STAGE 6 NPY
# ================================================================

def map_dataframe(df, patient_col, nodule_col, sop_col):

    paths = []
    missing = []

    for _, row in df.iterrows():

        key = (
            str(row[patient_col]),
            str(row[nodule_col]),
            str(row[sop_col]),
        )

        p = npy_index.get(key)

        if p is None:
            paths.append(None)
            missing.append(key)
        else:
            paths.append(str(p))

    return paths, missing


train_paths, train_missing = map_dataframe(
    train_df,
    train_patient_col,
    train_nodule_col,
    train_sop_col,
)

val_paths, val_missing = map_dataframe(
    val_df,
    val_patient_col,
    val_nodule_col,
    val_sop_col,
)


print()
print("TRAIN mapped:", sum(p is not None for p in train_paths))
print("TRAIN missing:", len(train_missing))

print("VAL mapped:", sum(p is not None for p in val_paths))
print("VAL missing:", len(val_missing))


if train_missing:
    raise RuntimeError(
        f"{len(train_missing)} training images could not be mapped."
    )

if val_missing:
    raise RuntimeError(
        f"{len(val_missing)} validation images could not be mapped."
    )


# ================================================================
# IMAGE LOADING
# ================================================================

def load_npy_images(paths, split_name):

    images = []

    print()
    print(
        f"Loading {split_name} images: {len(paths)}"
    )

    for i, path in enumerate(paths):

        arr = np.load(path)

        arr = np.asarray(arr, dtype=np.float32)

        if arr.shape != (224, 224):
            raise RuntimeError(
                f"Unexpected image shape {arr.shape}\n"
                f"File: {path}"
            )

        if not np.isfinite(arr).all():
            raise RuntimeError(
                f"Non-finite values found:\n{path}"
            )

        arr = np.clip(arr, 0.0, 1.0)

        images.append(arr)

        if (i + 1) % 1000 == 0:
            print(
                f"  Loaded {i + 1}/{len(paths)}"
            )

    x = np.stack(images, axis=0)

    x = torch.from_numpy(x).unsqueeze(1)

    return x


train_images = load_npy_images(
    train_paths,
    "TRAIN",
)

val_images = load_npy_images(
    val_paths,
    "VALIDATION",
)


train_labels = torch.tensor(
    train_df["Stage_Label"].values,
    dtype=torch.float32,
)

val_labels = torch.tensor(
    val_df["Stage_Label"].values,
    dtype=torch.float32,
)


print()
print("TRAIN tensor:", tuple(train_images.shape))
print("VAL tensor:", tuple(val_images.shape))

print()
print(
    "Train min/max:",
    float(train_images.min()),
    float(train_images.max()),
)

print(
    "Train mean/std:",
    float(train_images.mean()),
    float(train_images.std()),
)


# ================================================================
# SAVE DATA VALIDATION REPORT
# ================================================================

validation_report = {
    "train_rows": int(len(train_df)),
    "validation_rows": int(len(val_df)),
    "train_label_counts": {
        str(k): int(v)
        for k, v in train_df["Stage_Label"]
        .value_counts()
        .sort_index()
        .items()
    },
    "validation_label_counts": {
        str(k): int(v)
        for k, v in val_df["Stage_Label"]
        .value_counts()
        .sort_index()
        .items()
    },
    "stage6_npy_count": int(len(npy_files)),
    "indexed_npy_count": int(len(npy_index)),
    "bad_filename_count": int(bad_names),
    "train_missing": int(len(train_missing)),
    "validation_missing": int(len(val_missing)),
    "train_shape": list(train_images.shape),
    "validation_shape": list(val_images.shape),
    "train_min": float(train_images.min()),
    "train_max": float(train_images.max()),
    "train_mean": float(train_images.mean()),
    "train_std": float(train_images.std()),
}

with open(
    REPORT_ROOT / "DATA_VALIDATION_REPORT.json",
    "w"
) as f:
    json.dump(
        validation_report,
        f,
        indent=4,
    )


# ================================================================
# EFFICIENTNET-B0
# ================================================================

print()
print("=" * 72)
print("LOADING EFFICIENTNET-B0")
print("=" * 72)

try:

    eff_weights = (
        models.EfficientNet_B0_Weights.DEFAULT
    )

    efficientnet = models.efficientnet_b0(
        weights=eff_weights
    )

except Exception as e:

    raise RuntimeError(
        "Could not load EfficientNet-B0 ImageNet weights.\n"
        "Make sure torchvision weights are available."
    ) from e


# ------------------------------------------------
# Modify first convolution for grayscale
# ------------------------------------------------

old_conv = efficientnet.features[0][0]

new_conv = nn.Conv2d(
    in_channels=1,
    out_channels=old_conv.out_channels,
    kernel_size=old_conv.kernel_size,
    stride=old_conv.stride,
    padding=old_conv.padding,
    dilation=old_conv.dilation,
    groups=old_conv.groups,
    bias=False,
)


with torch.no_grad():

    new_conv.weight.copy_(
        old_conv.weight.mean(
            dim=1,
            keepdim=True
        )
    )


efficientnet.features[0][0] = new_conv


# ------------------------------------------------
# Remove classifier
# ------------------------------------------------

efficientnet.classifier = nn.Identity()


efficientnet = efficientnet.to(DEVICE)


# ------------------------------------------------
# Freeze
# ------------------------------------------------

for p in efficientnet.parameters():
    p.requires_grad = False

efficientnet.eval()


EFFICIENTNET_DIM = 1280

print(
    f"EfficientNet feature dimension: "
    f"{EFFICIENTNET_DIM}"
)


# ================================================================
# SWIN-TINY
# ================================================================

print()
print("=" * 72)
print("LOADING SWIN-TINY")
print("=" * 72)


swin_weights = models.Swin_T_Weights.DEFAULT

swin = models.swin_t(
    weights=swin_weights
)


SWIN_DIM = swin.head.in_features

print(
    f"Swin feature dimension: {SWIN_DIM}"
)


# ================================================================
# STAGE 16 CHECKPOINT
# ================================================================

if not STAGE16_CHECKPOINT.exists():

    raise FileNotFoundError(
        f"Stage 16 checkpoint not found:\n"
        f"{STAGE16_CHECKPOINT}"
    )


checkpoint = torch.load(
    STAGE16_CHECKPOINT,
    map_location="cpu",
)


print()
print(
    "Checkpoint type:",
    type(checkpoint)
)


if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint[
            "model_state_dict"
        ]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint[
            "state_dict"
        ]

    else:

        state_dict = checkpoint

else:

    raise RuntimeError(
        "Unexpected checkpoint format."
    )


# ================================================================
# DIAGNOSTIC SWIN CHECKPOINT LOADING
# ================================================================

current_state = swin.state_dict()

raw_missing = [
    k for k in current_state
    if k not in state_dict
]

raw_unexpected = [
    k for k in state_dict
    if k not in current_state
]


print()
print("Raw missing keys:", len(raw_missing))
print("Raw unexpected keys:", len(raw_unexpected))

if raw_missing:
    print("Raw missing:")
    for k in raw_missing[:20]:
        print(" ", k)

if raw_unexpected:
    print("Raw unexpected:")
    for k in raw_unexpected[:20]:
        print("Raw unexpected:")
        print(" ", k)


# ------------------------------------------------
# Remove classifier-head mismatch
# ------------------------------------------------

filtered_state = {}

for k, v in state_dict.items():

    if k.startswith("head."):
        continue

    if k == "head.weight":
        continue

    if k == "head.bias":
        continue

    filtered_state[k] = v


backbone_missing = [
    k for k in current_state
    if k not in filtered_state
    and not k.startswith("head.")
]

backbone_unexpected = [
    k for k in filtered_state
    if k not in current_state
]


print()
print(
    "Backbone missing:",
    len(backbone_missing)
)

print(
    "Backbone unexpected:",
    len(backbone_unexpected)
)


if backbone_missing:

    raise RuntimeError(
        "Swin backbone has missing keys."
    )

if backbone_unexpected:

    raise RuntimeError(
        "Swin backbone has unexpected keys."
    )


load_result = swin.load_state_dict(
    filtered_state,
    strict=False,
)


final_missing = [
    k for k in load_result.missing_keys
    if not k.startswith("head.")
]

final_unexpected = list(
    load_result.unexpected_keys
)


print()
print(
    "Final non-head missing:",
    len(final_missing)
)

print(
    "Final unexpected:",
    len(final_unexpected)
)


if final_missing or final_unexpected:

    raise RuntimeError(
        "Swin backbone checkpoint loading failed."
    )


# ================================================================
# CONVERT SWIN CLASSIFIER TO 768-D FEATURE EXTRACTOR
# ================================================================
# torchvision Swin-Tiny returns 1000 ImageNet logits unless its head is
# replaced. The fusion network expects the 768-dimensional pooled features.
swin.head = nn.Identity()

# Sanity-check the expected output dimension before extracting any features.
if SWIN_DIM != 768:
    raise RuntimeError(f"Unexpected Swin-Tiny feature dimension: {SWIN_DIM}")

# ================================================================
# FREEZE SWIN
# ================================================================

for p in swin.parameters():
    p.requires_grad = False

swin.eval()

swin = swin.to(DEVICE)


# ================================================================
# FEATURE EXTRACTION FUNCTION
# ================================================================

@torch.no_grad()
def extract_features(
    model,
    images,
    model_name,
    batch_size=64,
):

    model.eval()

    dataset = TensorDataset(images)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    outputs = []

    print()
    print(
        f"Extracting {model_name} features..."
    )

    for i, (batch,) in enumerate(loader):

        batch = batch.to(
            DEVICE,
            non_blocking=True
        )

        if model_name == "Swin-Tiny":

            batch = batch.repeat(
                1,
                3,
                1,
                1
            )

        features = model(batch)

        features = features.float()

        outputs.append(
            features.cpu()
        )

        if (
            (i + 1) % 10 == 0
            or (i + 1) == len(loader)
        ):

            print(
                f"  Batch {i + 1}/{len(loader)}"
            )

    return torch.cat(
        outputs,
        dim=0
    )


# ================================================================
# FEATURE CACHE PATHS
# ================================================================

TRAIN_EFF_CACHE = (
    FEATURE_ROOT /
    "TRAIN_EFFICIENTNET_B0_FEATURES_V2.pt"
)

VAL_EFF_CACHE = (
    FEATURE_ROOT /
    "VAL_EFFICIENTNET_B0_FEATURES_V2.pt"
)

TRAIN_SWIN_CACHE = (
    FEATURE_ROOT /
    "TRAIN_SWINTINY_FEATURES_768D_V2.pt"
)

VAL_SWIN_CACHE = (
    FEATURE_ROOT /
    "VAL_SWINTINY_FEATURES_768D_V2.pt"
)


# ================================================================
# EXTRACT OR LOAD EFFICIENTNET FEATURES
# ================================================================

if (
    TRAIN_EFF_CACHE.exists()
    and VAL_EFF_CACHE.exists()
):

    print()
    print(
        "Loading cached EfficientNet features..."
    )

    train_eff = torch.load(
        TRAIN_EFF_CACHE,
        map_location="cpu",
        weights_only=False,
    )

    val_eff = torch.load(
        VAL_EFF_CACHE,
        map_location="cpu",
        weights_only=False,
    )

else:

    train_eff = extract_features(
        efficientnet,
        train_images,
        "EfficientNet-B0",
        batch_size=64,
    )

    val_eff = extract_features(
        efficientnet,
        val_images,
        "EfficientNet-B0",
        batch_size=64,
    )

    torch.save(
        train_eff,
        TRAIN_EFF_CACHE,
    )

    torch.save(
        val_eff,
        VAL_EFF_CACHE,
    )


# ================================================================
# EXTRACT OR LOAD SWIN FEATURES
# ================================================================

if (
    TRAIN_SWIN_CACHE.exists()
    and VAL_SWIN_CACHE.exists()
):

    print()
    print(
        "Loading cached Swin-Tiny features..."
    )

    train_swin = torch.load(
        TRAIN_SWIN_CACHE,
        map_location="cpu",
        weights_only=False,
    )

    val_swin = torch.load(
        VAL_SWIN_CACHE,
        map_location="cpu",
        weights_only=False,
    )

else:

    train_swin = extract_features(
        swin,
        train_images,
        "Swin-Tiny",
        batch_size=32,
    )

    val_swin = extract_features(
        swin,
        val_images,
        "Swin-Tiny",
        batch_size=32,
    )

    torch.save(
        train_swin,
        TRAIN_SWIN_CACHE,
    )

    torch.save(
        val_swin,
        VAL_SWIN_CACHE,
    )


# ================================================================
# FEATURE VALIDATION
# ================================================================

print()
print("=" * 72)
print("FEATURE VALIDATION")
print("=" * 72)

print(
    "TRAIN EfficientNet:",
    tuple(train_eff.shape)
)

print(
    "TRAIN Swin:",
    tuple(train_swin.shape)
)

print(
    "VAL EfficientNet:",
    tuple(val_eff.shape)
)

print(
    "VAL Swin:",
    tuple(val_swin.shape)
)


if train_eff.shape != (
    len(train_df),
    1280,
):

    raise RuntimeError(
        "Unexpected training EfficientNet feature shape."
    )


if val_eff.shape != (
    len(val_df),
    1280,
):

    raise RuntimeError(
        "Unexpected validation EfficientNet feature shape."
    )


if train_swin.shape != (
    len(train_df),
    768,
):

    raise RuntimeError(
        "Unexpected training Swin feature shape."
    )


if val_swin.shape != (
    len(val_df),
    768,
):

    raise RuntimeError(
        "Unexpected validation Swin feature shape."
    )


for name, tensor in [
    ("train_eff", train_eff),
    ("val_eff", val_eff),
    ("train_swin", train_swin),
    ("val_swin", val_swin),
]:

    if not torch.isfinite(tensor).all():

        raise RuntimeError(
            f"Non-finite values in {name}."
        )


# ================================================================
# FEATURE STANDARDIZATION (FIT ON TRAIN ONLY)
# ================================================================
# Frozen backbones can emit very different feature scales. Fit means/stds
# on training features only, then apply the same transforms to validation.
# Save these statistics for a later, properly held-out test evaluation.
EFF_MEAN = train_eff.mean(dim=0, keepdim=True)
EFF_STD = train_eff.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
SWIN_MEAN = train_swin.mean(dim=0, keepdim=True)
SWIN_STD = train_swin.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)

train_eff = ((train_eff - EFF_MEAN) / EFF_STD).float()
val_eff = ((val_eff - EFF_MEAN) / EFF_STD).float()
train_swin = ((train_swin - SWIN_MEAN) / SWIN_STD).float()
val_swin = ((val_swin - SWIN_MEAN) / SWIN_STD).float()

SCALER_PATH = REPORT_ROOT / "FEATURE_STANDARDIZATION_V2.pt"
torch.save({
    "eff_mean": EFF_MEAN,
    "eff_std": EFF_STD,
    "swin_mean": SWIN_MEAN,
    "swin_std": SWIN_STD,
}, SCALER_PATH)

print("Feature standardization applied using training data only.")


# ================================================================
# FREE MEMORY
# ================================================================

del efficientnet
del swin

del train_images
del val_images

if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ================================================================
# FUSION MODEL
# ================================================================

class EfficientNetSwinFusion(nn.Module):

    def __init__(
        self,
        dropout=0.30,
        projection_dim=256,
        fusion_hidden=128,
    ):

        super().__init__()

        # ------------------------------------------------
        # EfficientNet projection
        # ------------------------------------------------

        self.eff_projection = nn.Sequential(

            nn.Linear(
                1280,
                projection_dim
            ),

            nn.LayerNorm(
                projection_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),
        )


        # ------------------------------------------------
        # Swin projection
        # ------------------------------------------------

        self.swin_projection = nn.Sequential(

            nn.Linear(
                768,
                projection_dim
            ),

            nn.LayerNorm(
                projection_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),
        )


        # ------------------------------------------------
        # Gating
        # ------------------------------------------------

        self.gate = nn.Sequential(

            nn.Linear(
                projection_dim * 2,
                fusion_hidden
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                fusion_hidden,
                2
            ),

            nn.Softmax(
                dim=1
            ),
        )


        # ------------------------------------------------
        # Fusion
        # ------------------------------------------------

        self.fusion = nn.Sequential(

            nn.Linear(
                projection_dim * 2,
                projection_dim
            ),

            nn.LayerNorm(
                projection_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),
        )


        # ------------------------------------------------
        # Classifier
        # ------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(
                projection_dim,
                128
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                128,
                64
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                64,
                1
            ),
        )


    def forward(
        self,
        eff_features,
        swin_features,
    ):

        eff = self.eff_projection(
            eff_features
        )

        sw = self.swin_projection(
            swin_features
        )

        combined = torch.cat(
            [eff, sw],
            dim=1
        )

        gates = self.gate(
            combined
        )

        eff_gated = eff * gates[:, 0:1]
        sw_gated = sw * gates[:, 1:2]

        gated = torch.cat(
            [eff_gated, sw_gated],
            dim=1
        )

        fused = self.fusion(
            gated
        )

        logits = self.classifier(
            fused
        )

        return logits.squeeze(1)


# ================================================================
# PARAMETER COUNT
# ================================================================

def count_trainable_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ================================================================
# METRICS
# ================================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold=0.5,
):

    y_true = np.asarray(
        y_true
    ).astype(int)

    probabilities = np.asarray(
        probabilities
    ).astype(float)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    auc = roc_auc_score(
        y_true,
        probabilities
    )

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            predictions
        )
    )

    sensitivity = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    specificity = (
        recall_score(
            y_true,
            predictions,
            pos_label=0,
            zero_division=0,
        )
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    mcc = matthews_corrcoef(
        y_true,
        predictions
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": float(auc),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "sensitivity": float(
            sensitivity
        ),
        "specificity": float(
            specificity
        ),
        "precision": float(
            precision
        ),
        "f1": float(f1),
        "mcc": float(mcc),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


# ================================================================
# THRESHOLD OPTIMIZATION
# ================================================================

def find_best_threshold(
    y_true,
    probabilities,
):

    thresholds = np.arange(
        0.10,
        0.91,
        0.01
    )

    rows = []

    for threshold in thresholds:

        metrics = calculate_metrics(
            y_true,
            probabilities,
            threshold,
        )

        rows.append(
            metrics
        )

    df = pd.DataFrame(rows)

    # Primary threshold selection:
    # maximize F1.
    #
    # If F1 ties, favor balanced accuracy.

    df = df.sort_values(
        [
            "f1",
            "balanced_accuracy",
        ],
        ascending=False,
    )

    best = df.iloc[0].to_dict()

    return best, df


# ================================================================
# TRAINING FUNCTION
# ================================================================

def train_configuration(
    config_id,
    lr,
    weight_decay,
    dropout,
    batch_size,
    sampler_mode,
    positive_weight_mode,
    max_epochs=15,
    patience=4,
):

    print()
    print("#" * 72)
    print(
        f"CONFIGURATION {config_id}"
    )
    print("#" * 72)

    print(
        f"LR:              {lr}"
    )

    print(
        f"Weight decay:    {weight_decay}"
    )

    print(
        f"Dropout:         {dropout}"
    )

    print(
        f"Batch size:      {batch_size}"
    )

    print(
        f"Sampler:         {sampler_mode}"
    )

    print(
        f"Positive weight: {positive_weight_mode}"
    )


    # ------------------------------------------------
    # Model
    # ------------------------------------------------

    model = EfficientNetSwinFusion(
        dropout=dropout,
        projection_dim=256,
        fusion_hidden=128,
    ).to(DEVICE)


    trainable_params = count_trainable_parameters(
        model
    )

    print(
        f"Trainable parameters: "
        f"{trainable_params:,}"
    )


    # ------------------------------------------------
    # Positive class weight
    # ------------------------------------------------

    n_benign = int(
        (train_labels == 0).sum()
    )

    n_malignant = int(
        (train_labels == 1).sum()
    )

    if positive_weight_mode == "balanced":

        positive_weight = (
            n_benign /
            n_malignant
        )

    elif positive_weight_mode == "none":

        positive_weight = 1.0

    else:

        positive_weight = float(
            positive_weight_mode
        )


    pos_weight_tensor = torch.tensor(
        [positive_weight],
        dtype=torch.float32,
        device=DEVICE,
    )


    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight_tensor
    )


    # ------------------------------------------------
    # Sampler
    # ------------------------------------------------

    if sampler_mode == "balanced":

        class_counts = torch.bincount(
            train_labels.long()
        ).float()

        class_weights = (
            1.0 / class_counts
        )

        sample_weights = (
            class_weights[
                train_labels.long()
            ]
        )

        sampler = WeightedRandomSampler(
            weights=sample_weights.double(),
            num_samples=len(
                train_labels
            ),
            replacement=True,
        )

        train_loader = DataLoader(
            TensorDataset(
                train_eff,
                train_swin,
                train_labels,
            ),
            batch_size=batch_size,
            sampler=sampler,
            num_workers=0,
            pin_memory=False,
        )

    else:

        train_loader = DataLoader(
            TensorDataset(
                train_eff,
                train_swin,
                train_labels,
            ),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
        )


    # ------------------------------------------------
    # Validation loader
    # ------------------------------------------------

    val_loader = DataLoader(
        TensorDataset(
            val_eff,
            val_swin,
            val_labels,
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )


    # ------------------------------------------------
    # Optimizer
    # ------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )


    # ------------------------------------------------
    # Scheduler
    # ------------------------------------------------

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        threshold=1e-4,
        min_lr=1e-6,
    )


    # ------------------------------------------------
    # Tracking
    # ------------------------------------------------

    best_auc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    checkpoint_path = (
        CHECKPOINT_ROOT /
        f"CONFIG_{config_id:02d}_BEST.pt"
    )


    # ============================================================
    # EPOCH LOOP
    # ============================================================

    for epoch in range(
        1,
        max_epochs + 1
    ):

        model.train()

        train_loss_total = 0.0
        train_count = 0


        # ------------------------------------------------
        # TRAIN
        # ------------------------------------------------

        for (
            eff_batch,
            swin_batch,
            labels,
        ) in train_loader:

            eff_batch = eff_batch.to(
                DEVICE
            )

            swin_batch = swin_batch.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )


            optimizer.zero_grad(
                set_to_none=True
            )


            logits = model(
                eff_batch,
                swin_batch,
            )


            loss = criterion(
                logits,
                labels,
            )


            loss.backward()


            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )


            optimizer.step()


            batch_count = (
                labels.size(0)
            )

            train_loss_total += (
                loss.item() *
                batch_count
            )

            train_count += (
                batch_count
            )


        train_loss = (
            train_loss_total /
            train_count
        )


        # ------------------------------------------------
        # VALIDATION
        # ------------------------------------------------

        model.eval()

        val_loss_total = 0.0
        val_count = 0

        val_probabilities = []
        val_targets = []


        with torch.no_grad():

            for (
                eff_batch,
                swin_batch,
                labels,
            ) in val_loader:

                eff_batch = eff_batch.to(
                    DEVICE
                )

                swin_batch = swin_batch.to(
                    DEVICE
                )

                labels = labels.to(
                    DEVICE
                )


                logits = model(
                    eff_batch,
                    swin_batch,
                )


                loss = criterion(
                    logits,
                    labels,
                )


                probabilities = torch.sigmoid(
                    logits
                )


                batch_count = (
                    labels.size(0)
                )

                val_loss_total += (
                    loss.item() *
                    batch_count
                )

                val_count += (
                    batch_count
                )


                val_probabilities.extend(
                    probabilities.cpu().numpy()
                )

                val_targets.extend(
                    labels.cpu().numpy()
                )


        val_loss = (
            val_loss_total /
            val_count
        )


        val_probabilities = np.asarray(
            val_probabilities
        )

        val_targets = np.asarray(
            val_targets
        ).astype(int)


        val_auc = roc_auc_score(
            val_targets,
            val_probabilities,
        )


        metrics_05 = calculate_metrics(
            val_targets,
            val_probabilities,
            threshold=0.50,
        )


        scheduler.step(
            val_auc
        )


        current_lr = (
            optimizer.param_groups[0]["lr"]
        )


        row = {
            "config_id": config_id,
            "epoch": epoch,
            "train_loss": float(
                train_loss
            ),
            "val_loss": float(
                val_loss
            ),
            "val_auc": float(
                val_auc
            ),
            "val_accuracy": metrics_05[
                "accuracy"
            ],
            "val_balanced_accuracy": metrics_05[
                "balanced_accuracy"
            ],
            "val_sensitivity": metrics_05[
                "sensitivity"
            ],
            "val_specificity": metrics_05[
                "specificity"
            ],
            "val_precision": metrics_05[
                "precision"
            ],
            "val_f1": metrics_05[
                "f1"
            ],
            "val_mcc": metrics_05[
                "mcc"
            ],
            "learning_rate": current_lr,
        }

        history.append(
            row
        )


        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss {train_loss:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"AUC {val_auc:.4f} | "
            f"Acc {metrics_05['accuracy']:.4f} | "
            f"F1 {metrics_05['f1']:.4f} | "
            f"LR {current_lr:.2e}"
        )


        # ------------------------------------------------
        # BEST CHECKPOINT
        # ------------------------------------------------

        if val_auc > best_auc:

            best_auc = val_auc

            best_epoch = epoch

            epochs_without_improvement = 0


            torch.save(
                {
                    "stage": "18B",
                    "config_id": config_id,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_auc": float(
                        best_auc
                    ),
                    "dropout": dropout,
                    "learning_rate": lr,
                    "weight_decay": weight_decay,
                    "batch_size": batch_size,
                    "sampler_mode": sampler_mode,
                    "positive_weight_mode": str(
                        positive_weight_mode
                    ),
                    "trainable_parameters": int(
                        trainable_params
                    ),
                    "feature_standardization_file": str(SCALER_PATH),
                },
                checkpoint_path,
            )

            print(
                f"  -> NEW BEST AUC: "
                f"{best_auc:.6f}"
            )

        else:

            epochs_without_improvement += 1


        # ------------------------------------------------
        # EARLY STOPPING
        # ------------------------------------------------

        if (
            epochs_without_improvement
            >= patience
        ):

            print(
                f"  -> Early stopping "
                f"after epoch {epoch}"
            )

            break


    # ============================================================
    # LOAD BEST CHECKPOINT
    # ============================================================

    best_checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        best_checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()


    # ============================================================
    # FINAL VALIDATION PREDICTIONS
    # ============================================================

    probabilities = []

    targets = []


    with torch.no_grad():

        for (
            eff_batch,
            swin_batch,
            labels,
        ) in val_loader:

            eff_batch = eff_batch.to(
                DEVICE
            )

            swin_batch = swin_batch.to(
                DEVICE
            )

            logits = model(
                eff_batch,
                swin_batch,
            )

            probs = torch.sigmoid(
                logits
            )

            probabilities.extend(
                probs.cpu().numpy()
            )

            targets.extend(
                labels.numpy()
            )


    probabilities = np.asarray(
        probabilities
    )

    targets = np.asarray(
        targets
    ).astype(int)


    # ============================================================
    # 0.50 METRICS
    # ============================================================

    final_metrics_05 = calculate_metrics(
        targets,
        probabilities,
        threshold=0.50,
    )


    # ============================================================
    # OPTIMAL VALIDATION THRESHOLD
    # ============================================================

    best_threshold_metrics, threshold_df = (
        find_best_threshold(
            targets,
            probabilities,
        )
    )


    threshold_path = (
        PREDICTION_ROOT /
        f"CONFIG_{config_id:02d}_THRESHOLD_ANALYSIS.csv"
    )

    threshold_df.to_csv(
        threshold_path,
        index=False,
    )


    # ============================================================
    # SAVE PREDICTIONS
    # ============================================================

    prediction_df = pd.DataFrame(
        {
            "true_label": targets,
            "probability_malignant": probabilities,
            "prediction_threshold_0_50": (
                probabilities >= 0.50
            ).astype(int),
            "prediction_best_validation_threshold": (
                probabilities
                >= best_threshold_metrics[
                    "threshold"
                ]
            ).astype(int),
        }
    )


    prediction_df.to_csv(
        PREDICTION_ROOT /
        f"CONFIG_{config_id:02d}_VALIDATION_PREDICTIONS.csv",
        index=False,
    )


    # ============================================================
    # FINAL CONFIG RESULT
    # ============================================================

    result = {
        "config_id": config_id,

        "learning_rate": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "batch_size": batch_size,

        "sampler_mode": sampler_mode,
        "positive_weight_mode": str(
            positive_weight_mode
        ),

        "best_epoch": best_epoch,

        "best_checkpoint_auc": float(
            best_auc
        ),

        # Metrics at threshold 0.5
        "auc": final_metrics_05[
            "roc_auc"
        ],

        "accuracy_0_50": final_metrics_05[
            "accuracy"
        ],

        "balanced_accuracy_0_50": (
            final_metrics_05[
                "balanced_accuracy"
            ]
        ),

        "sensitivity_0_50": final_metrics_05[
            "sensitivity"
        ],

        "specificity_0_50": final_metrics_05[
            "specificity"
        ],

        "precision_0_50": final_metrics_05[
            "precision"
        ],

        "f1_0_50": final_metrics_05[
            "f1"
        ],

        "mcc_0_50": final_metrics_05[
            "mcc"
        ],

        # Threshold optimized metrics
        "best_threshold": best_threshold_metrics[
            "threshold"
        ],

        "accuracy_best_threshold": (
            best_threshold_metrics[
                "accuracy"
            ]
        ),

        "balanced_accuracy_best_threshold": (
            best_threshold_metrics[
                "balanced_accuracy"
            ]
        ),

        "sensitivity_best_threshold": (
            best_threshold_metrics[
                "sensitivity"
            ]
        ),

        "specificity_best_threshold": (
            best_threshold_metrics[
                "specificity"
            ]
        ),

        "precision_best_threshold": (
            best_threshold_metrics[
                "precision"
            ]
        ),

        "f1_best_threshold": (
            best_threshold_metrics[
                "f1"
            ]
        ),

        "mcc_best_threshold": (
            best_threshold_metrics[
                "mcc"
            ]
        ),

        "trainable_parameters": (
            trainable_params
        ),

        "checkpoint": str(
            checkpoint_path
        ),
    }


    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        REPORT_ROOT /
        f"CONFIG_{config_id:02d}_HISTORY.csv",
        index=False,
    )


    print()
    print(
        f"CONFIG {config_id} COMPLETE"
    )

    print(
        f"Best AUC: "
        f"{result['auc']:.6f}"
    )

    print(
        f"F1 @ 0.50: "
        f"{result['f1_0_50']:.6f}"
    )

    print(
        f"F1 @ tuned threshold: "
        f"{result['f1_best_threshold']:.6f}"
    )

    print(
        f"Best threshold: "
        f"{result['best_threshold']:.2f}"
    )


    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


    return result


# ================================================================
# HYPERPARAMETER SEARCH SPACE
# ================================================================
#
# Controlled search.
#
# We intentionally do NOT run every possible combination.
#
# These configurations target the main issues observed in Stage 18:
#   - low sensitivity
#   - low F1
#   - rapid overfitting
#
# ================================================================

TUNING_CONFIGS = [
    # Balanced sampling without additional positive-class weighting.
    {"lr": 3e-4, "weight_decay": 1e-3, "dropout": 0.30, "batch_size": 64,  "sampler_mode": "balanced", "positive_weight_mode": "none"},
    {"lr": 1e-4, "weight_decay": 1e-3, "dropout": 0.30, "batch_size": 64,  "sampler_mode": "balanced", "positive_weight_mode": "none"},
    {"lr": 5e-5, "weight_decay": 1e-3, "dropout": 0.30, "batch_size": 64,  "sampler_mode": "balanced", "positive_weight_mode": "none"},
    {"lr": 1e-4, "weight_decay": 5e-4, "dropout": 0.20, "batch_size": 64,  "sampler_mode": "balanced", "positive_weight_mode": "none"},
    {"lr": 1e-4, "weight_decay": 5e-3, "dropout": 0.40, "batch_size": 64,  "sampler_mode": "balanced", "positive_weight_mode": "none"},
    {"lr": 2e-4, "weight_decay": 1e-3, "dropout": 0.40, "batch_size": 64,  "sampler_mode": "balanced", "positive_weight_mode": "none"},
    # Natural sampling with class weighting (do not also oversample).
    {"lr": 1e-4, "weight_decay": 1e-3, "dropout": 0.30, "batch_size": 64,  "sampler_mode": "none", "positive_weight_mode": "balanced"},
    {"lr": 5e-5, "weight_decay": 1e-3, "dropout": 0.30, "batch_size": 64,  "sampler_mode": "none", "positive_weight_mode": "balanced"},
    {"lr": 1e-4, "weight_decay": 5e-4, "dropout": 0.20, "batch_size": 128, "sampler_mode": "none", "positive_weight_mode": "balanced"},
    # Natural sampling without class weighting as a control.
    {"lr": 1e-4, "weight_decay": 1e-3, "dropout": 0.30, "batch_size": 64,  "sampler_mode": "none", "positive_weight_mode": "none"},
    {"lr": 3e-4, "weight_decay": 5e-3, "dropout": 0.40, "batch_size": 128, "sampler_mode": "none", "positive_weight_mode": "none"},
    {"lr": 5e-5, "weight_decay": 5e-4, "dropout": 0.20, "batch_size": 128, "sampler_mode": "none", "positive_weight_mode": "none"},
]


# ================================================================
# SAVE SEARCH SPACE
# ================================================================

with open(
    REPORT_ROOT / "HYPERPARAMETER_SEARCH_SPACE.json",
    "w"
) as f:

    json.dump(
        TUNING_CONFIGS,
        f,
        indent=4,
    )


# ================================================================
# RUN TUNING
# ================================================================

print()
print("=" * 72)
print("STARTING HYPERPARAMETER TUNING")
print("=" * 72)

print(
    f"Configurations: "
    f"{len(TUNING_CONFIGS)}"
)

print(
    "TEST DATA: NOT LOADED"
)


all_results = []

overall_start = time.time()


for i, config in enumerate(
    TUNING_CONFIGS,
    start=1,
):

    set_seed(
        SEED + i
    )

    try:

        result = train_configuration(
            config_id=i,
            lr=config["lr"],
            weight_decay=config[
                "weight_decay"
            ],
            dropout=config[
                "dropout"
            ],
            batch_size=config[
                "batch_size"
            ],
            sampler_mode=config[
                "sampler_mode"
            ],
            positive_weight_mode=config[
                "positive_weight_mode"
            ],
            max_epochs=40,
            patience=8,
        )

        all_results.append(
            result
        )

        interim_df = pd.DataFrame(
            all_results
        )

        interim_df.to_csv(
            REPORT_ROOT /
            "TUNING_RESULTS_PROGRESS.csv",
            index=False,
        )

    except Exception as e:

        print()
        print(
            f"CONFIG {i} FAILED:"
        )

        print(
            repr(e)
        )

        failure = {
            "config_id": i,
            "error": repr(e),
            **config,
        }

        all_results.append(
            failure
        )

        pd.DataFrame(
            all_results
        ).to_csv(
            REPORT_ROOT /
            "TUNING_RESULTS_PROGRESS.csv",
            index=False,
        )


overall_time = (
    time.time() -
    overall_start
)


# ================================================================
# FINAL TUNING RESULTS
# ================================================================

results_df = pd.DataFrame(
    all_results
)


results_path = (
    REPORT_ROOT /
    "TUNING_RESULTS.csv"
)

results_df.to_csv(
    results_path,
    index=False,
)


# ================================================================
# SELECT BEST CONFIGURATION
# ================================================================

valid_results = results_df[
    results_df["auc"].notna()
].copy()


if len(valid_results) == 0:

    raise RuntimeError(
        "No tuning configuration completed successfully."
    )


# Primary:
#   Validation ROC-AUC
#
# Secondary:
#   F1
#
# Third:
#   Balanced Accuracy

valid_results = valid_results.sort_values(
    [
        "auc",
        "f1_0_50",
        "balanced_accuracy_0_50",
    ],
    ascending=False,
)


best_result = (
    valid_results.iloc[0]
)


best_config_id = int(
    best_result["config_id"]
)


# ================================================================
# COPY BEST CHECKPOINT
# ================================================================

best_config_checkpoint = (
    CHECKPOINT_ROOT /
    f"CONFIG_{best_config_id:02d}_BEST.pt"
)

final_best_checkpoint = (
    CHECKPOINT_ROOT /
    "BEST_STAGE18B_EFFICIENTNET_SWINTINY_TUNED.pt"
)


if best_config_checkpoint.exists():

    import shutil

    shutil.copy2(
        best_config_checkpoint,
        final_best_checkpoint,
    )


# ================================================================
# SAVE BEST RESULT
# ================================================================

best_result_dict = (
    best_result.to_dict()
)

best_result_dict[
    "selection_rule"
] = (
    "Highest validation ROC-AUC; "
    "ties resolved by F1 and balanced accuracy"
)

best_result_dict[
    "test_loaded"
] = False

best_result_dict[
    "total_tuning_runtime_seconds"
] = overall_time

best_result_dict[
    "final_best_checkpoint"
] = str(
    final_best_checkpoint
)


with open(
    REPORT_ROOT /
    "BEST_CONFIGURATION.json",
    "w"
) as f:

    json.dump(
        best_result_dict,
        f,
        indent=4,
        default=str,
    )


# ================================================================
# PRINT FINAL SUMMARY
# ================================================================

print()
print()
print("=" * 72)
print("STAGE 18B HYPERPARAMETER TUNING COMPLETE")
print("=" * 72)

print()
print(
    f"Configurations attempted: "
    f"{len(TUNING_CONFIGS)}"
)

print(
    f"Configurations completed: "
    f"{len(valid_results)}"
)

print()
print(
    "BEST CONFIGURATION:"
)

print(
    f"Config ID:              "
    f"{best_config_id}"
)

print(
    f"Learning rate:          "
    f"{best_result['learning_rate']}"
)

print(
    f"Weight decay:            "
    f"{best_result['weight_decay']}"
)

print(
    f"Dropout:                "
    f"{best_result['dropout']}"
)

print(
    f"Batch size:             "
    f"{best_result['batch_size']}"
)

print(
    f"Sampler:                "
    f"{best_result['sampler_mode']}"
)

print(
    f"Positive weight:        "
    f"{best_result['positive_weight_mode']}"
)

print()
print(
    "BEST VALIDATION RESULTS:"
)

print(
    f"ROC-AUC:                "
    f"{best_result['auc']:.6f}"
)

print(
    f"Accuracy @ 0.50:        "
    f"{best_result['accuracy_0_50']:.6f}"
)

print(
    f"Balanced Accuracy:      "
    f"{best_result['balanced_accuracy_0_50']:.6f}"
)

print(
    f"Sensitivity @ 0.50:    "
    f"{best_result['sensitivity_0_50']:.6f}"
)

print(
    f"Specificity @ 0.50:     "
    f"{best_result['specificity_0_50']:.6f}"
)

print(
    f"Precision @ 0.50:       "
    f"{best_result['precision_0_50']:.6f}"
)

print(
    f"F1 @ 0.50:              "
    f"{best_result['f1_0_50']:.6f}"
)

print(
    f"MCC @ 0.50:             "
    f"{best_result['mcc_0_50']:.6f}"
)

print()
print(
    "TUNED THRESHOLD:"
)

print(
    f"Threshold:              "
    f"{best_result['best_threshold']:.2f}"
)

print(
    f"Accuracy:               "
    f"{best_result['accuracy_best_threshold']:.6f}"
)

print(
    f"Balanced Accuracy:      "
    f"{best_result['balanced_accuracy_best_threshold']:.6f}"
)

print(
    f"Sensitivity:            "
    f"{best_result['sensitivity_best_threshold']:.6f}"
)

print(
    f"Specificity:            "
    f"{best_result['specificity_best_threshold']:.6f}"
)

print(
    f"Precision:              "
    f"{best_result['precision_best_threshold']:.6f}"
)

print(
    f"F1:                     "
    f"{best_result['f1_best_threshold']:.6f}"
)

print(
    f"MCC:                    "
    f"{best_result['mcc_best_threshold']:.6f}"
)

print()
print(
    "BEST CHECKPOINT:"
)

print(
    final_best_checkpoint
)

print()
print(
    "TUNING RESULTS:"
)

print(
    results_path
)

print()
print(
    "TEST DATA LOADED: NO"
)

print()
print(
    f"Total tuning runtime: "
    f"{overall_time / 60:.2f} minutes"
)

print()
print("=" * 72)
print("STAGE 18B PASS")
print("=" * 72)
