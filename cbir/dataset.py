"""Generate a reproducible 30-image synthetic dataset."""
from pathlib import Path
import cv2
import numpy as np


def generate_dataset(directory: Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    palette = [(220, 80, 60), (60, 170, 235), (70, 180, 90),
               (190, 95, 190), (60, 200, 200)]  # BGR
    for family in range(6):
        for variant in range(5):
            img = np.full((256, 256, 3), (245, 245, 245), np.uint8)
            color = palette[variant]
            if family == 0:  # filled circles
                cv2.circle(img, (128 + variant * 5 - 10, 128), 43 + variant * 7, color, -1)
                cv2.circle(img, (128, 128), 18, (255, 255, 255), -1)
            elif family == 1:  # polygons
                n = variant + 3
                angles = np.linspace(0, 2*np.pi, n, endpoint=False) - np.pi/2
                pts = np.array([[128+90*np.cos(a),128+90*np.sin(a)] for a in angles], dtype=np.int32)
                cv2.fillPoly(img, [pts], color)
            elif family == 2:  # parallel stripes
                for x in range(-256, 512, 26 + variant * 3):
                    cv2.line(img, (x, 0), (x+variant*7, 255), color, 10)
            elif family == 3:  # landscapes
                img[:] = (235, 215-variant*10, 150+variant*10)
                pts = np.array([[0,210],[45,110+variant*5],[95,170],
                                [155,80+variant*5],[256,195],[256,256],[0,256]], np.int32)
                cv2.fillPoly(img,[pts],color)
                cv2.circle(img,(205,52),28,(50,220,250),-1)
            elif family == 4:  # symbols
                cv2.rectangle(img,(40,40),(216,216),color,5)
                cv2.line(img,(55,195),(195,55),color,12)
                cv2.circle(img,(128,128),22+variant*7,color,4)
            else:  # textured mosaic
                for y in range(0,256,32):
                    for x in range(0,256,32):
                        jitter = rng.integers(-38,39,3)
                        c = tuple(int(np.clip(v+j,0,255)) for v,j in zip(color,jitter))
                        cv2.rectangle(img,(x,y),(x+30,y+30),c,-1)
            filename = directory / f"{['circles','polygons','stripes','landscape','symbols','mosaic'][family]}_{variant+1:02d}.png"
            cv2.imwrite(str(filename),img)
