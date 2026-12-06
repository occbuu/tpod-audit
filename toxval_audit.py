"""Build an exploratory repeated-dose oral rat anchor from ToxValDB ToxRefDB."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

RELEASE = "toxval_all_res_toxval_v97_0_ToxRefDB.xlsx"
FILTER = {
    "SOURCE": {"ToxRefDB"},
    "SPECIES_COMMON": {"Rat"},
    "EXPOSURE_ROUTE": {"oral"},
    "TOXVAL_TYPE": {"NOAEL"},
    "QUALIFIER": {"="},
    "TOXVAL_UNITS": {"mg/kg-day"},
    "STUDY_TYPE": {"chronic", "subchronic"},
}


def oral_noael(path, ids):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["toxval"]
        # The published workbook declares A1:A1 despite containing the full export.
        sheet.reset_dimensions()
        rows = iter(sheet.values)
        names = next(rows)
        filters = {names.index(key): values for key, values in FILTER.items()}
        id_index = names.index("DTXSID")
        dose_index = names.index("TOXVAL_NUMERIC")
        source_index = names.index("SOURCE_HASH")
        records = []
        for row in rows:
            chem = row[id_index]
            if chem not in ids or any(row[i] not in allowed for i, allowed in filters.items()):
                continue
            dose = pd.to_numeric(row[dose_index], errors="coerce")
            if np.isfinite(dose) and dose > 0:
                records.append((chem, row[source_index], dose))
    finally:
        workbook.close()
    records = pd.DataFrame(records, columns=["chem", "source_hash", "dose"])
    # Each source record contributes once per chemical, independent of repeated rows.
    study_min = records.groupby(["chem", "source_hash"], dropna=False).dose.min()
    anchor = study_min.groupby("chem").median().rename("oral_rat_noael").reset_index()
    anchor["oral_rat_noael"] = np.log10(anchor["oral_rat_noael"])
    return anchor, {"release": path.name, "filters": {k: sorted(v) for k,v in FILTER.items()},
                    "n_rows": len(records), "n_source_records": len(study_min), "n_chemicals": len(anchor)}


if __name__ == "__main__":
    root = Path("data/processed")
    ids = set()
    for study in ["heparg","u2os"]:
        ids.update(pd.read_csv(root/f"endpoint_{study}.csv", usecols=["chem"]).chem)
    table, meta = oral_noael(Path("data/raw/toxvaldb")/RELEASE, ids)
    if table.empty:
        raise ValueError("No eligible NOAEL records matched the test cohorts")
    table.to_csv(root/"oral_rat_noael.csv",index=False)
    (root/"oral_rat_noael.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(meta)
