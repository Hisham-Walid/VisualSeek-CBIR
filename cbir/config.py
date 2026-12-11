"""Paths and fixed settings for VisualSeek."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_DIR = ROOT / "data" / "original"
PREPROCESSED_DIR = ROOT / "data" / "preprocessed"
TOP_K = 5
IMAGE_SIZE = (256, 256)
