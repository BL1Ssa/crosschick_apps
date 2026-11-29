"""Konstanta bersama untuk training, export, dan inference."""

from pathlib import Path

MODEL_NAME = "mobilenetv4_conv_small"
IMAGE_SIZE = 224  # R224
INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 3)

# Normalisasi ImageNet (sama dengan bobot timm `mobilenetv4_conv_small.e2400_r224_in1k`).
# Normalisasi ditanam di dalam model, sehingga input model = RGB float32 0..255.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TFLITE_BASENAME = "freshness_mnv4s_r224"
LABELS_FILENAME = "labels.txt"
CALIBRATION_FILENAME = "calibration.json"

# ---- Kontrak model v1.0 (CLAUDE.md §4, §7.6) -------------------------------------------------
# Urutan kelas = urutan output softmax = isi labels.txt (alfabetis).
CLASS_NAMES = ("segar", "tidak_segar")
OUTPUT_CLASS = "freshness_class"  # softmax 2 kelas
OUTPUT_TIME = "storage_h"         # regresi t̂: lama simpan (jam) sejak foto pertama
# Rerata onset_h 5 sampel MD_CQE_2023 (dataset/labels_report.md). Nilai awal calibration.json;
# dikalibrasi ulang dengan uji lapangan tanpa retrain.
ONSET_H = 10.01

# ---- Lokasi default ----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "dataset"
SPLITS_DIR = DATASET_DIR / "splits"
RUNS_DIR = REPO_ROOT / "training" / "runs"
PRETRAINED_WEIGHTS = REPO_ROOT / "training" / "weights" / "mnv4_conv_small_imagenet.weights.h5"
