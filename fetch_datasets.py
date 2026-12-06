"""Download the official Data Commons inputs and record checksums."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

BASE = "https://epa-ccte-httr.s3.amazonaws.com"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE284nnn/GSE284321/suppl"
TOX21 = "https://clowder.edap-cluster.com/api/files/6a85a260e4b0731a36bd04cc"
RELEASE = "toxcast/pubchem_invitrodb_v4_3_19AUG2026.zip"


def sources():
    result = {
        "epa_httr_data_dictionary.md": f"{BASE}/AWS_Open_Data_Prog-CCTE_HTTR-Data_Dictionary.md",
        "u2os_counts/Count_data.md5": f"{BASE}/httr_u2os_toxcast/Count_data/Count_data.md5",
        "heparg_geo/GSE284321_metadata.xlsx": f"{GEO}/GSE284321_metadata.xlsx",
        RELEASE: TOX21,
        "toxcast/assay_annotations_v43.xlsx":
            "https://clowder.edap-cluster.com/api/files/68af6bd3e4b02565fc7c3aa8",
        "NCBI2Reactome_All_Levels.txt":
            "https://reactome.org/download/current/NCBI2Reactome_All_Levels.txt",
        "toxvaldb/toxval_all_res_toxval_v97_0_ToxRefDB.xlsx":
            "https://clowder.edap-cluster.com/api/files/68d3f821e4b02565fc7deb07",
        "toxvaldb/column_dictionary_v9_7_0.xlsx":
            "https://clowder.edap-cluster.com/api/files/68d3f77be4b02565fc7de6bb",
    }
    for study in ["httr_u2os_toxcast", "httr_heparg2d_toxcast"]:
        for suffix in ["metadata_sample_info_w_qc_metrics", "probe_manifest"]:
            name = f"{study}_{suffix}.csv"
            result[name] = f"{BASE}/{study}/{name}"
    for group in range(1, 30):
        name = f"u2os_pg{group}_count_data.csv"
        result[f"u2os_counts/{name}"] = f"{BASE}/httr_u2os_toxcast/Count_data/{name}"
        name = f"GSE284321_heparg_pg{group}_count_data.csv.gz"
        result[f"heparg_geo/{name}"] = f"{GEO}/{name}"
    return result


def download(item):
    path, url = item
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=120) as source, staging.open("wb") as target:
            size = source.headers.get("Content-Length")
            shutil.copyfileobj(source, target, 1024*1024)
        if size and int(size) != staging.stat().st_size:
            raise ValueError(f"Incomplete download for {path}")
        staging.replace(path)
    print(path, flush=True)


def run(root, manifest_only, workers):
    files = sources()
    if not manifest_only:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(download, [(root / path, url) for path, url in files.items()]))
    manifest = []
    for name, url in files.items():
        path = root / name
        entry = {"path": name, "url": url}
        if path.is_file():
            with path.open("rb") as content:
                entry["sha256"] = hashlib.file_digest(content, "sha256").hexdigest()
            entry["bytes"] = path.stat().st_size
        else:
            entry["status"] = "missing"
        manifest.append(entry)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run(args.out, args.manifest_only, args.workers)
