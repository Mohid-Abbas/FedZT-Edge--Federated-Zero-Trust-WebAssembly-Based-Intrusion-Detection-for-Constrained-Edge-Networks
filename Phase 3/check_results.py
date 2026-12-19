"""Audit baseline CSV summaries against the saved per-seed JSON records."""
import csv
import json
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent / "results"
for dataset in ("unsw_nb15", "cicids2017"):
    records = json.loads((RESULTS / "raw_logs" / f"baselines_{dataset}.json").read_text())
    with (RESULTS / "tables" / f"baselines_summary_{dataset}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = {"B1", "B2", "B3", "B4", "B5", "B6", "FedZT-Edge"}
    if len(rows) != 7 or {row["ID"] for row in rows} != ids or len(records) != 21:
        raise ValueError(f"Unexpected records for {dataset}")
    for row in rows:
        group = [rec for rec in records if rec["baseline_id"] == row["ID"]]
        if sorted(rec["seed"] for rec in group) != [42, 101, 2024]:
            raise ValueError(f"Unexpected seeds for {dataset} {row['ID']}")
        for key, label in [("f1", "F1_Mean"), ("accuracy", "Accuracy_Mean")]:
            value = mean(rec[key] for rec in group)
            if abs(value - float(row[label])) > 0.00005001:
                raise ValueError(f"Mismatch for {dataset} {row['ID']} {key}")
    print(f"{dataset}: 21 runs, 7 configurations, all means verified.")
