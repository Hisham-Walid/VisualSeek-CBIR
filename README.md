# 🔎 VisualSeek — Content-Based Image Retrieval

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?logo=streamlit&logoColor=white)

**VisualSeek** is an educational CBIR application that retrieves similar images by comparing their visual features. It demonstrates image preprocessing, color and edge descriptors, SIFT keypoint matching, ranked similarity search, and performance comparisons in an interactive Streamlit UI.

## Two implementations

| Version | Purpose | Dataset | SURF |
|---|---|---|---|
| Streamlit application (repository root) | Interactive visual search | 30 synthetic images | Optional OpenCV SURF |
| [Academic Jupyter notebook](notebooks/CBIR_Project.ipynb) | Algorithm experiments and explanations | 30 attributed photographs | Mahotas SURF |

For the notebook, see [installation and dataset instructions](notebooks/README.md). Its original image files are not yet included; source URLs and licenses are recorded in [image_sources.csv](notebooks/image_sources.csv). Use a separate virtual environment for each implementation. Notebook outputs were cleared for publication; rerun locally after obtaining the images.

## Features

- **Dataset:** 30 reproducible synthetic images across six visual families.
- **Preprocessing:** Resize to 256 × 256 pixels; compare original, Gaussian blur, and median filtering.
- **HSV histogram:** 16×4×4 normalized histogram ranked with 1 − Bhattacharyya distance.
- **Canny spatial:** Edge map summarized in a 4×4 density grid and x/y projections; cosine similarity.
- **SIFT:** Local keypoint descriptors matched using BFMatcher and Lowe's ratio test.
- **Optional SURF:** Only displayed if genuine SURF is available in the OpenCV installation. Standard pip wheels often disable it.
- **Retrieval:** Select a sample image or upload your own, show five ranked matches, and compare methods with timings.

## Quick start

Use **Python 3.11 or 3.12**:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows, you can alternatively run `setup_windows.bat` followed by `run_app.bat`.

The app automatically creates the sample dataset if it is missing. To regenerate it manually:

```bash
python scripts/generate_dataset.py
```

## How it works

1. Generate or load 30 sample images.
2. Resize and denoise both reference images and the chosen query image.
3. Extract descriptor vectors or local keypoint descriptors.
4. Compute method-specific similarity scores and sort them in descending order.
5. Display the top five *non-self* matches with scores and measured retrieval times.

> **Note:** Scores are normalized within each method but are **not calibrated for comparison between methods**. A high HSV score does not mean the same thing as an equally high SIFT score.

## Repository layout

```text
app.py                    Streamlit interface
cbir/config.py            Configuration and paths
cbir/dataset.py           Reproducible image generator
cbir/preprocessing.py     Resize and noise reduction
cbir/features.py          HSV, Canny, SIFT, optional SURF
cbir/retrieval.py         Index, comparison, ranking
scripts/generate_dataset.py
scripts/benchmark.py
 tests/test_pipeline.py    Unit and end-to-end smoke tests
 docs/                     Dataset provenance and discussion notes
```

## Tests and benchmark

```bash
python -m pytest -q
python scripts/benchmark.py
```

The benchmark measures **precision@5** using synthetic design-family labels, not semantic understanding of real photographs. Execution time depends on the machine and runtime environment. Running the benchmark writes a local `benchmark_results.csv`.

## Limitations

- A 30-image synthetic dataset is intentionally small and does not represent real-world image search.
- HSV histograms ignore spatial placement; Canny is sensitive to thresholds and contrast.
- Simple images may contain few SIFT keypoints, giving a zero match score.
- Standard OpenCV wheels do not usually support running genuine SURF; the app reports whether it is available.

## Technologies

Python · OpenCV · NumPy · Streamlit · pandas · pytest

## Project context

Built as an image processing / computer vision coursework demonstration. This repository contains a **reconstructed implementation** of the original project interface because some source modules were not available in the files shared for publication. It should be reviewed against the original coursework before being described as the exact submitted version.
