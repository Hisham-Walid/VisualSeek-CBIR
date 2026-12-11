"""Global HSV, spatial Canny, and local keypoint descriptors."""
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass(frozen=True)
class SurfStatus:
    available: bool
    reason: str


def surf_status() -> SurfStatus:
    try:
        factory = cv2.xfeatures2d.SURF_create
        factory(400)
        return SurfStatus(True, 'Available in this OpenCV build.')
    except (AttributeError, cv2.error) as exc:
        return SurfStatus(False, 'Unavailable: this OpenCV build does not enable genuine SURF.')


def extract(image: np.ndarray, method: str):
    if method == 'HSV histogram':
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0,1,2], None, [16,4,4], [0,180,0,256,0,256])
        hist = hist.astype(np.float32)
        return hist / max(float(hist.sum()),1e-12)
    if method == 'Canny spatial':
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = (cv2.Canny(gray,75,150) > 0).astype(np.float32)
        blocks = [float(block.mean()) for row in np.vsplit(edges,4) for block in np.hsplit(row,4)]
        projection_x = edges.mean(axis=0).reshape(16,16).mean(axis=1)
        projection_y = edges.mean(axis=1).reshape(16,16).mean(axis=1)
        return np.asarray(blocks+list(projection_x)+list(projection_y),dtype=np.float32)
    if method in ('SIFT','SURF'):
        detector = cv2.SIFT_create(nfeatures=700) if method == 'SIFT' else cv2.xfeatures2d.SURF_create(400)
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        _, descriptors = detector.detectAndCompute(gray,None)
        return descriptors
    raise ValueError(f'Unknown method: {method}')


def similarity(a, b, method: str) -> float:
    if method == 'HSV histogram':
        d = cv2.compareHist(a.flatten(),b.flatten(),cv2.HISTCMP_BHATTACHARYYA)
        return float(np.clip(1-d,0,1))
    if method == 'Canny spatial':
        denom = float(np.linalg.norm(a)*np.linalg.norm(b))
        return float(np.clip(np.dot(a,b)/denom,0,1)) if denom else 0.0
    if a is None or b is None or len(a)<2 or len(b)<2:
        return 0.0
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(a,b,k=2)
    good = sum(1 for pair in pairs if len(pair)==2 and pair[0].distance < .75*pair[1].distance)
    return float(min(1., good/min(len(a),len(b))))
