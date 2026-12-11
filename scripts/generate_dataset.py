"""Generate 30 sample PNGs with deterministic visual families."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbir.config import ORIGINAL_DIR
from cbir.dataset import generate_dataset
if __name__ == '__main__':
    generate_dataset(ORIGINAL_DIR)
    print(f'Generated {len(list(ORIGINAL_DIR.glob("*.png")))} images in {ORIGINAL_DIR}')
