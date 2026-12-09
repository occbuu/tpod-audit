# Transcriptomic endpoint audit

Research code for *Sensitivity of transcriptomic points of departure to endpoint definition and sparse dose design*. The analysis compares six transcriptomic point-of-departure definitions across HepaRG and U-2 OS, evaluates sparse recovery and frozen transfer in both directions, benchmarks conformal intervals and dose follow-up, and compares endpoints with filtered Tox21 AC50 and ToxValDB NOAEL values.

## Installation and quick check

Run these commands from the repository root in an activated Python virtual environment. The study used Python 3.14.8. Benchmark versions are recorded in `requirements-analysis-lock.txt`.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python render_revision.py --summary-only
```

The last command uses the included aggregate JSON files to create five figures and five LaTeX tables in `generated/`. The matched-anchor scatter plot uses per-chemical outputs from the full workflow.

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

## Reviewer sensitivity analyses

After creating the two original cohort arrays, regenerate both probe panels and run the reviewer comparisons from the analysis directory.

```powershell
python prepare_u2os.py --heparg --peer data/processed/u2os.npz --rank-own-panel --out data/processed/heparg_own.npz
python prepare_u2os.py --peer data/processed/heparg_own.npz --out data/processed/u2os_heparg_panel.npz
python review_audit.py wells
python review_audit.py heparg
python review_audit.py u2os
python review_noise.py
python tcpl_reference.py
python render_revision.py
```

The optional R comparator requires R and CRAN tcplfit2. For a headless run, `--source DIRECTORY` accepts the unpacked official CRAN source and requires the package numDeriv. The default comparison starts from all 117 held-out U-2 OS chemicals with filtered Tox21 matches. Use --cohort pilot to regenerate the original seeded 30-chemical sensitivity. Run the original endpoint audit to regenerate the training-constant and conformal sensitivity summaries.

See the [interactive demo](demo_app/README.md).

EPA identifies August 2025 as the invitrodb v4.3 database release. The PubChem export used for this study is the separate ZIP snapshot named 19AUG2026 in the manifest. Its download endpoint and size were verified by a range request against the local copy.
