"""Streamlit interface for the educational CBIR system."""

from pathlib import Path
from time import perf_counter

import cv2
import pandas as pd
import streamlit as st

from cbir.config import ORIGINAL_DIR, PREPROCESSED_DIR, TOP_K
from cbir.dataset import generate_dataset
from cbir.features import surf_status
from cbir.preprocessing import bgr_to_rgb, preprocess
from cbir.retrieval import CBIRIndex

st.set_page_config(page_title="VisualSeek CBIR", page_icon="🔎", layout="wide")


def ensure_data() -> None:
    if len(list(ORIGINAL_DIR.glob("*.png"))) != 30:
        generate_dataset(ORIGINAL_DIR)


@st.cache_resource(show_spinner="Building feature index…")
def get_index(filter_name: str, include_surf: bool) -> tuple[CBIRIndex, float]:
    started = perf_counter()
    index = CBIRIndex(ORIGINAL_DIR, filter_name=filter_name, include_surf=include_surf)
    return index, (perf_counter() - started) * 1000


def show_results(response, method: str) -> None:
    st.subheader(f"Top {len(response.results)} — {method}")
    columns = st.columns(len(response.results))
    for rank, (column, result) in enumerate(zip(columns, response.results), start=1):
        with column:
            st.image(str(result.path), width="stretch")
            st.markdown(f"**#{rank} {result.path.stem}**")
            st.metric("Similarity", f"{result.score:.4f}")
    st.caption(
        f"Query feature: {response.query_feature_ms:.2f} ms · "
        f"Comparisons: {response.comparison_ms:.2f} ms · "
        f"Total retrieval: {response.query_feature_ms + response.comparison_ms:.2f} ms"
    )


ensure_data()
surf = surf_status()

st.title("🔎 VisualSeek: Content-Based Image Retrieval")
st.write("Retrieve visually similar images using color, spatial edge layout, or local keypoints.")

with st.sidebar:
    st.header("Search settings")
    filter_name = st.selectbox("Noise-removal filter", ["gaussian", "median", "none"], format_func=str.title)
    methods = ["HSV histogram", "Canny spatial", "SIFT"]
    if surf.available:
        methods.append("SURF")
    method = st.selectbox("Feature method", methods)
    compare_all = st.checkbox("Compare all available methods", value=False)
    st.info("SURF: " + surf.reason)
    st.caption("Similarity scores are normalized to 0–1 within each method, but are not calibrated across methods.")

source_type = st.radio("Query source", ["Select from dataset", "Upload an image"], horizontal=True)
selected_path = None
uploaded_bytes = None
if source_type == "Select from dataset":
    names = sorted(path.name for path in ORIGINAL_DIR.glob("*.png"))
    selected_name = st.selectbox("Dataset image", names)
    selected_path = ORIGINAL_DIR / selected_name
    query_source = selected_path
else:
    uploaded = st.file_uploader("Upload PNG, JPEG, BMP, or WebP", type=["png", "jpg", "jpeg", "bmp", "webp"])
    if uploaded is None:
        st.info("Upload an image to begin.")
        st.stop()
    uploaded_bytes = uploaded.getvalue()
    query_source = uploaded_bytes

st.subheader("Preprocessing demonstration")
original = preprocess(query_source, "none")
gaussian = preprocess(query_source, "gaussian")
median = preprocess(query_source, "median")
preview_columns = st.columns(3)
for column, label, image in zip(preview_columns, ["Resized original", "Gaussian 7×7, σ=1.5", "Median 5×5"], [original, gaussian, median]):
    column.image(bgr_to_rgb(image), caption=f"{label} — 256×256", width="stretch")

index, index_ms = get_index(filter_name, surf.available)
st.caption(f"Indexed {index.count} images with {filter_name} preprocessing in {index_ms:.1f} ms (cached after first build).")

if st.button("Find similar images", type="primary", width="stretch"):
    chosen_methods = list(index.features) if compare_all else [method]
    timing_rows = []
    for chosen in chosen_methods:
        response = index.search(query_source, chosen, top_k=TOP_K, exclude_path=selected_path)
        show_results(response, chosen)
        timing_rows.append({
            "Method": chosen,
            "Query feature (ms)": response.query_feature_ms,
            "Compare 30 images (ms)": response.comparison_ms,
            "Total (ms)": response.query_feature_ms + response.comparison_ms,
            "Best score": response.results[0].score if response.results else 0.0,
        })
    if len(timing_rows) > 1:
        st.subheader("Method timing comparison")
        st.dataframe(pd.DataFrame(timing_rows).style.format(precision=3), width="stretch")
        st.caption("HSV emphasizes overall color; Canny emphasizes coarse structure; SIFT/SURF emphasize repeatable local keypoints.")

with st.expander("How the scores work"):
    st.markdown(
        """
        - **HSV histogram:** `1 − Bhattacharyya distance` between normalized 3-D histograms.
        - **Canny spatial:** cosine similarity between a 4×4 edge-density grid plus x/y projections.
        - **SIFT / SURF:** Lowe-ratio good matches divided by the smaller descriptor count.

        The selected dataset query is excluded from results so the trivial self-match does not occupy rank 1.
        """
    )

