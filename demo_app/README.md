# tPOD Audit demo

Run from the root of the tPOD Audit repository.

```powershell
python -m pip install -r demo_app/requirements.txt
python -m streamlit run demo_app/app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. The app includes a seeded 30-chemical sample from the public U-2 OS cohort, the endpoint and anchor summaries used for concordance, and the archived interval and dose replay results. Live correlations characterize this particular sample. The full cohort is shown in the Concordance tab.

For uploads, download either template and preserve the column names and nominal concentration units. The assay input must be the preprocessed response relative to vehicle for the study's 2,000-probe panel. The free-offset means model requires more than four measured concentrations. The demo does not process raw counts.

The conformal controls replay independently computed calibration thresholds at nominal levels 80% through 99%. The follow-up controls replay decisions among previously measured concentrations. For a Git-based Streamlit service, set the entry point to `demo_app/app.py`.

From the repository root, regenerate the bundled exploratory assets with `python -m demo_app.make_demo_bundle ../Model2` after rebuilding the analyses in the adjacent Model2 folder.
