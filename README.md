# Transcriptomic endpoint audit

Research code for Paper 2. The analysis compares six transcriptomic point-of-departure definitions across HepaRG and U-2 OS, tests frozen HepaRG-to-U-2 OS transfer, benchmarks conformal intervals and dose follow-up, and compares endpoints with filtered Tox21 AC50 and ToxValDB NOAEL values.

## Installation and quick check

Run these commands from the repository root in an activated Python virtual environment. The study used Python 3.14.8 and the versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python render_revision.py --summary-only
```

The last command uses the included aggregate JSON files to create five figures and three LaTeX tables in `generated/`. The matched-anchor scatter plot uses per-chemical outputs from the full workflow.

## Full analysis

```bash
python fetch_datasets.py
python prepare_u2os.py
python prepare_u2os.py --match-u2os data/processed/u2os.npz
python endpoint_audit.py
python bioactivity_audit.py --prepare
python toxval_audit.py
python bioactivity_audit.py
python hill_sensitivity.py
python followup_audit.py
python render_revision.py
```

The download and 128-draw curve evaluation can take substantial disk space and time. Raw counts and caches stay in the ignored `data/` directory. `data-sources.json` records the download URLs and SHA-256 values used in the manuscript. On each run the fetcher writes a fresh manifest to `data/raw/manifest.json`. Reactome's download URL tracks the current release, so retain the version matching the snapshot checksum for exact reproduction.

The two lines share an ordered feature panel and split assignments for shared DTXSIDs. The frozen transfer fit uses HepaRG training curves and residual donors. Target training data establish the common panel and endpoint scale, while target calibration uses a separate split.

Primary input sources are the [EPA HTTr Open Data Registry](https://registry.opendata.aws/epa-ccte-httr/), [GEO GSE284321](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284321), [EPA invitrodb v4.3](https://doi.org/10.23645/epacomptox.6062623.v14), [Reactome](https://reactome.org/download-data), and [ToxValDB](https://doi.org/10.23645/epacomptox.20394501).
