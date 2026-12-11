"""Leave-one-out precision@5 based on synthetic filename family."""
import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbir.config import ORIGINAL_DIR, ROOT
from cbir.dataset import generate_dataset
from cbir.retrieval import CBIRIndex

def benchmark():
    generate_dataset(ORIGINAL_DIR)
    index=CBIRIndex(ORIGINAL_DIR)
    rows=[]
    for method in index.features:
        precision=[]
        elapsed=[]
        for path in index.paths:
            response=index.search(path,method,top_k=5,exclude_path=path)
            family=path.stem.rsplit('_',1)[0]
            precision.append(sum(r.path.stem.rsplit('_',1)[0]==family for r in response.results)/5)
            elapsed.append(response.query_feature_ms+response.comparison_ms)
        rows.append({'method':method,'mean_precision_at_5':round(sum(precision)/len(precision),4),'mean_retrieval_ms':round(sum(elapsed)/len(elapsed),4)})
    with (ROOT/'benchmark_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    for row in rows:print(row)

if __name__ == '__main__':benchmark()
