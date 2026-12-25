"""Writes the 17 E1 configs (Dummy + 4 model families x 4 candidates) from the candidate lists of the model modules.

Usage (from the repository root): python -m scripts.generate_e1_configs <output folder>"""
import json
import os
import sys

from src.models import FAMILIES


def main(out):
    os.makedirs(out, exist_ok=True)
    n = 0
    for fam, mod in FAMILIES.items():
        for c in mod.CANDIDATES:
            cfg = {"experiment_id": f"E1_{c['id']}", "family": fam, "candidate_id": c["id"],
                   "strategy": "S0", "target": "y_raw", "sampling": "natural"}
            json.dump(cfg, open(os.path.join(out, cfg["experiment_id"] + ".json"), "w", encoding="utf-8"), indent=1,
                      ensure_ascii=False)
            n += 1
    print(n, "configs written")


if __name__ == "__main__":
    main(sys.argv[1])
