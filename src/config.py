# -*- coding: utf-8 -*-
"""Central configuration for the rigorous overhaul pipeline (shared by all scripts)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACT_DIR = ROOT / "activations"
FIG_DIR = ROOT / "figures"
TABLE_DIR = ROOT / "tables"
LOG_DIR = ROOT / "logs"
CKPT_DIR = ROOT / "checkpoints"

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
MODEL_REVISION = "786c16252c0fc58ee9adac063f8337cc4a7a497a"
PRETRAINED_WEIGHT_SHA256 = "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8"

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
CLASSES_ZH = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车"]

CONV_LAYERS = ["relu", "layer1", "layer2", "layer3"]
SINGLE_LAYERS = ["relu", "layer1", "layer2", "layer3", "pool"]
GAP_LAYERS = ["gap_relu", "gap_layer1", "gap_layer2", "gap_layer3"]

N_UNITS_PER_LAYER = 512
N_POOL_UNITS = 64
UNIT_SEED = 1234
SPLIT_SEED = 20261225
# Keep the data split fixed when repeating the paired training experiment.
MATCHED_SEEDS = (20261225, 20261226, 20261227)


def matched_suffix(seed):
    """Keep the historical file names for the first matched run."""
    return "" if seed == MATCHED_SEEDS[0] else f"_{seed}"


# Disjoint CIFAR-10 test splits (per class out of 1000 test images per class)
N_CLEAN_PER_CLASS = 200          # 2000 clean images for templates / clean-fitted readouts
N_NOISY_PER_CLASS = 150          # 1500 disjoint noisy evaluation images
N_ROB_PER_CLASS = 150            # 1500 additional disjoint images for robustness check
ROT_PER_CLASS = 2                # 20 images for continuous rotation experiments

PIXEL_SIGMAS = [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4]
TRIALS_NOISY = 30
ROB_SIGMAS = [0.01, 0.05, 0.1, 0.2]
ROB_TRIALS = 20
UNIF_SIGMAS = [0.05, 0.1, 0.2]
UNIF_TRIALS = 20
MASK_PS = [0.1, 0.2, 0.3]        # preliminary grid for internal masks (both element & channel)
MASK_TRIALS = 30

NOISE_SEED_BASE = 50000          # pixel Gaussian & uniform noise seeds derive from this
MASK_SEED_BASE = 70000
PAIR_CAT_DOG = (3, 5)

# Cross-validation & bootstrap settings
CV_FOLDS = 5
CORR_CV_FOLDS = 3
LR_C_CLEAN = 1.0                 # clean-fitted logistic regression (after StandardScaler)
LR_C_NOISY = 0.1                 # noise-refit logistic regression (fixed a priori, never tuned on test)
LR_C_SHUFFLE = 0.5               # trial-shuffle original/shuffled paired decoding
LR_TOL = 1e-3
LR_MAX_ITER = 300
LR_THREADS = 8                   # threadpool limits per BLAS op

N_BOOTSTRAP = 1000               # image-level cluster bootstrap resamples
MIN_MEAN_ACTIVE = 1e-4

# Restrained scientific palette: deep teal (#1F6E6C), persimmon (#B8563F), cold grays; no default blue
TEAL = "#1F6E6C"
PERSIMMON = "#B8563F"
GRAY_DARK = "#2B323B"
GRAY_MID = "#6B7480"
PALETTE_5 = ["#5B6470", "#8FA3A2", "#4C8D89", "#1F6E6C", "#B8563F"]
COLORS = {
    "black": "#222222",
    "gray": "#6B7480",
    "teal": "#1F6E6C",
    "persimmon": "#B8563F",
    "blue": "#1F6E6C",
    "green": "#B8563F",
    "vermillion": "#B8563F",
    "orange": "#6B7480",
    "skyblue": "#8FA3A2",
    "purple": "#4C8D89",
    "yellow": "#D9C2A3",
    "slate": "#4A5A6A",
    "teal_mid": "#5AA8A5",
    "teal_pale": "#BFDEDC",
    "teal_light": "#8ECBC8",
    "teal_deep": "#1F6E6C",
    "persimmon_light": "#D89A8B",
}
