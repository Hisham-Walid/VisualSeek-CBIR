# Discussion guide

- **CBIR:** Compare images based on visual descriptors rather than text labels.
- **Preprocessing:** Resize all queries and dataset images to 256 × 256. Optionally apply Gaussian or median filtering.
- **HSV:** Normalize 16×4×4 color histograms, then use 1 minus Bhattacharyya distance. Color histograms ignore object position.
- **Canny spatial:** Compute Canny edges; summarize 4×4 regional density and 16-bin horizontal/vertical projections. Compare with cosine similarity.
- **SIFT:** Extract local keypoint descriptors, match with BFMatcher, apply Lowe 0.75 ratio test, normalize by smaller descriptor count.
- **SURF:** Optional and only available if the installed OpenCV build enables the patented/nonfree implementation.
- **Scores:** Each descriptor creates its own ranking; 0–1 scores should not be directly compared across methods.
- **Evaluation:** Precision@5 uses known synthetic design-family labels. It does not measure recognition of real scenes.
