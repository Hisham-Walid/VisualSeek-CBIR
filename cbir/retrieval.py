"""In-memory feature index and similarity ranking."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from .preprocessing import preprocess
from .features import extract, similarity

@dataclass
class SearchResult:
    path: Path
    score: float

@dataclass
class SearchResponse:
    results: list[SearchResult]
    query_feature_ms: float
    comparison_ms: float

class CBIRIndex:
    def __init__(self, original_dir: Path, filter_name: str='gaussian', include_surf: bool=False):
        self.filter_name=filter_name
        self.paths=sorted(Path(original_dir).glob('*.png'))
        self.features={method: [] for method in ['HSV histogram','Canny spatial','SIFT'] + (['SURF'] if include_surf else [])}
        for path in self.paths:
            image=preprocess(path,filter_name)
            for method, collection in self.features.items():
                collection.append(extract(image,method))
        self.count=len(self.paths)

    def search(self, query_source, method: str, top_k: int=5, exclude_path=None) -> SearchResponse:
        if method not in self.features:
            raise ValueError(f'Unknown method: {method}')
        start=perf_counter()
        query=extract(preprocess(query_source,self.filter_name),method)
        feature_ms=(perf_counter()-start)*1000
        start=perf_counter()
        excluded=Path(exclude_path).resolve() if exclude_path is not None else None
        scores=[SearchResult(p,similarity(query,f,method)) for p,f in zip(self.paths,self.features[method]) if excluded is None or p.resolve()!=excluded]
        scores.sort(key=lambda r:(-r.score,r.path.name))
        comparison_ms=(perf_counter()-start)*1000
        return SearchResponse(scores[:max(0,top_k)],feature_ms,comparison_ms)
