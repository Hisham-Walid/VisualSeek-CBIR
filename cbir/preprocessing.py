"""Resize, noise removal, and color conversion."""
from pathlib import Path
import cv2
import numpy as np
from .config import IMAGE_SIZE


def preprocess(source: Path | bytes | str, filter_name: str = 'gaussian') -> np.ndarray:
    if isinstance(source, bytes):
        img = cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(source))
    if img is None:
        raise ValueError('Could not decode the supplied image')
    img = cv2.resize(img, IMAGE_SIZE)
    if filter_name == 'gaussian':
        return cv2.GaussianBlur(img, (7, 7), 1.5)
    if filter_name == 'median':
        return cv2.medianBlur(img, 5)
    if filter_name == 'none':
        return img
    raise ValueError(f'Unknown noise-removal filter: {filter_name}')


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
