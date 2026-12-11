"""Small reproducibility and retrieval smoke tests."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from cbir.dataset import generate_dataset
from cbir.preprocessing import preprocess
from cbir.features import extract,similarity,surf_status
from cbir.retrieval import CBIRIndex

def test_generated_dataset(tmp_path):
    generate_dataset(tmp_path)
    paths=list(tmp_path.glob('*.png'))
    assert len(paths)==30
    assert all(cv2.imread(str(p)).shape==(256,256,3) for p in paths)

def test_preprocessing(tmp_path):
    generate_dataset(tmp_path)
    source=next(tmp_path.glob('*.png'))
    for kind in ('gaussian','median','none'):
        assert preprocess(source,kind).shape==(256,256,3)
    assert preprocess(source.read_bytes(),'none').shape==(256,256,3)

def test_features(tmp_path):
    generate_dataset(tmp_path)
    im=preprocess(next(tmp_path.glob('*.png')))
    for name in ('HSV histogram','Canny spatial','SIFT'):
        f=extract(im,name)
        assert 0 <= similarity(f,f,name) <= 1
    assert len(extract(im,'Canny spatial'))==48
    assert abs(float(extract(im,'HSV histogram').sum())-1)<1e-5
    assert isinstance(surf_status().available,bool)

def test_retrieval_excludes_query(tmp_path):
    generate_dataset(tmp_path)
    ix=CBIRIndex(tmp_path)
    q=ix.paths[0]
    for method in ix.features:
        res=ix.search(q,method,top_k=5,exclude_path=q)
        assert len(res.results)==5
        assert all(r.path != q for r in res.results)
        assert all(res.results[i].score>=res.results[i+1].score for i in range(4))
