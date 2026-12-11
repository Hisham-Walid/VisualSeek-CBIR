# CBIR Image Retrieval

This project contains one Jupyter notebook that compares HSV color, Canny edge, real OpenCV SIFT, and genuine Mahotas SURF retrieval on 30 attributed images.

## Windows 11 installation

Open PowerShell in this folder and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name cbir-project --display-name "Python 3 (CBIR)"
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` in the remaining commands.

## Run the notebook

```powershell
jupyter notebook CBIR_Project.ipynb
```

In Jupyter or VS Code, select the **Python 3 (CBIR)** kernel. Use **Restart Kernel and Run All Cells**. Keep `dataset`, `queries`, `image_sources.csv`, and the notebook in their current relative locations.

## Change the query

In **Section 11**, choose one method:

```python
query_method = "dataset"
query_index = 0
```

or:

```python
query_method = "external"
query_path = Path("queries/car_query.jpg")
```

Then run Section 11 and the later retrieval cells, or restart and run all cells. Valid supplied external examples are `car_query.jpg`, `flower_query.jpg`, `building_query.jpg`, `fruit_query.jpg`, and `animal_query.jpg`.

Image creators, source pages, and licenses are recorded in `image_sources.csv`.

## Dataset availability

The original image files are not included in this upload. Use `image_sources.csv` to locate the attributed images and save them at the listed relative filenames before running the notebook. Saved notebook outputs were cleared for publication; rerun locally to reproduce them.
