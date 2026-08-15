"""
Configuration File
Image Captioning using ResNet50 + LSTM (Show and Tell)
"""

import os
import torch


# ======================================================
# Project Directories
# ======================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data"
)

CHECKPOINT_DIR = os.path.join(
    BASE_DIR,
    "checkpoints"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)


# ======================================================
# Create Directories
# ======================================================

os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ======================================================
# Dataset Paths
# ======================================================

TRAIN_IMAGE_DIR = os.path.join(
    DATA_DIR,
    "train2017"
)

# Your actual validation images are here:
#
# D:\Image Captioning\data\val2017\val2017
#
# Therefore we need two "val2017" folders.

VAL_IMAGE_DIR = os.path.join(
    DATA_DIR,
    "val2017",
    "val2017"
)


TRAIN_CAPTION_FILE = os.path.join(
    DATA_DIR,
    "annotations",
    "captions_train2017.json"
)


VAL_CAPTION_FILE = os.path.join(
    DATA_DIR,
    "annotations",
    "captions_val2017.json"
)


# ======================================================
# Image Parameters
# ======================================================

IMAGE_SIZE = 224


# ======================================================
# Vocabulary
# ======================================================

FREQUENCY_THRESHOLD = 5

VOCAB_PATH = os.path.join(
    CHECKPOINT_DIR,
    "vocab.json"
)


# ======================================================
# Training Hyperparameters
# ======================================================

BATCH_SIZE = 32

NUM_WORKERS = 0

LEARNING_RATE = 1e-4


# ======================================================
# Training Epochs
# ======================================================

# 7 epochs have already been completed.

NUM_EPOCHS = 10


# ======================================================
# Model Parameters
# ======================================================

EMBED_SIZE = 256

HIDDEN_SIZE = 512

NUM_LAYERS = 1

DROPOUT = 0.5


# ======================================================
# Device
# ======================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ======================================================
# Checkpoint Paths
# ======================================================

MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "image_caption_model.pth"
)


# ======================================================
# Random Seed
# ======================================================

SEED = 42