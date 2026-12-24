"""Combined source manifest of the raw data files.

Usage:
    python -m src.data.source_manifest <data_manifest.csv> <STATS19 folder> <download manifest.csv> <output.csv>

Combines:
  - the measurements of the 15 CSVs (rows, columns, size, SHA-256; data_manifest.csv from join_stats19_tables.py) and
    the SHA-256 of the two documentation files;
  - the download manifest: source URL, download time and notes; its other folders (2026 provisional files, live
    check, Wayback, 2026-11 revision) are carried over as they are;
  - 2026 rows: file name, row count and hash only; values are not read. The row counts come from the schema check of
    the provisional 2026 files.
For a file listed in both, the two SHA-256 values are compared (hash_check); a mismatch stops the script.
"""
import sys, os
import pandas as pd

from .join_stats19_tables import sha256

COLS = ["file", "folder", "table", "period", "rows", "columns", "size_bytes", "sha256", "source_url",
        "downloaded_utc", "dft_release_date", "licence", "access", "note", "hash_check"]
LIC = "Open Government Licence v3.0"
ROWS_2026 = {"collision": 69643, "vehicle": 126452, "casualty": 88466}   # schema check of the provisional 2026 files

# The severity adjustment probabilities are in the casualty files. The DfT road safety statistics team confirmed in
# writing (after the original analysis) which data the adjustment model was fitted on.
ADJUSTMENT_NOTE = ("severity adjustment probabilities: model fitted on 2004-2025 data, no 2026 data; the 2025 final "
                   "values have not changed since first release (written confirmation from the DfT road safety statistics team)")


def note_text(note, extra=""):
    """Note of a download-manifest row, with an optional extra remark appended after "; ".

    pandas reads an empty note cell as NaN. Only this value is treated as an empty note, so that a missing note neither
    stops the script nor produces "nan" or a leading separator; the other columns are used as read.
    """
    text = "" if pd.isna(note) else str(note)
    if not extra:
        return text
    return f"{text}; {extra}" if text.strip() else extra


def build_source_manifest(dm_path, src, download_manifest_path):
    """Return the combined manifest as a DataFrame with the columns COLS."""
    a = pd.read_csv(download_manifest_path)
    a_main = a[a.folder == "data/raw/stats19"].set_index("file")
    rows = []

    # 1) the 15 CSVs (measured here + download provenance)
    for r in pd.read_csv(dm_path).itertuples():
        f = os.path.basename(r.file)
        ar = a_main.loc[f]
        assert ar.sha256 == r.sha256, f"download and measured hashes differ: {f}"
        rows.append({"file": f, "folder": "data/raw/stats19", "table": r.table, "period": str(r.year), "rows": r.rows,
                     "columns": r.columns, "size_bytes": r.size_bytes, "sha256": r.sha256, "source_url": ar.url,
                     "downloaded_utc": ar.downloaded_utc,
                     "dft_release_date": "30.07.2026", "licence": LIC, "access": "open",
                     "note": note_text(ar.note, ADJUSTMENT_NOTE if r.table == "casualty" else ""), "hash_check": "download=measured"})

    # 2) documentation files (measured hash, download provenance)
    for f, t in (("dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx", "data_guide"),
                 ("dft-road-casualty-statistics-severity-adjustment-figure-guidance.docx", "severity_adjustment_guidance")):
        p = os.path.join(src, f)
        h = sha256(p)
        ar = a_main.loc[f]
        assert ar.sha256 == h, f"download and measured hashes differ: {f}"
        rows.append({"file": f, "folder": "data/raw/stats19", "table": t, "period": "", "rows": "", "columns": "",
                     "size_bytes": os.path.getsize(p), "sha256": h, "source_url": ar.url, "downloaded_utc": ar.downloaded_utc,
                     "dft_release_date": "", "licence": LIC, "access": "open",
                     "note": note_text(ar.note, "sheet name 2024_code_list, file name 2025: version not confirmed" if t == "data_guide" else ""),
                     "hash_check": "download=measured"})

    # 3) the download manifest's other folders (as they are; not measured here)
    for r in a[a.folder != "data/raw/stats19"].itertuples():
        is26 = "provisional-2026" in r.file
        t = next((x for x in ("collision", "vehicle", "casualty") if f"-{x}-" in r.file), "")
        rows.append({"file": r.file, "folder": r.folder, "table": t,
                     "period": "2026 (January-November file; test January-June)" if is26 else "",
                     "rows": ROWS_2026[t] if is26 else "", "columns": "", "size_bytes": r.size_bytes, "sha256": r.sha256,
                     "source_url": r.url, "downloaded_utc": r.downloaded_utc, "dft_release_date": "", "licence": LIC,
                     "access": "metadata_only (locked until the final evaluation)" if is26 else "open",
                     "note": note_text(r.note, "row count from the schema check" if is26 else ""), "hash_check": "download_only"})

    out = pd.DataFrame(rows, columns=COLS)
    # mark copies with identical content (e.g. live check = local file)
    dup = out.duplicated("sha256", keep=False)
    out.loc[dup & (out.hash_check == "download_only"), "hash_check"] = "download_only; same hash as the data/raw/stats19 copy"
    return out


def main(argv=None):
    dm_path, src, download_manifest_path, out_path = (sys.argv[1:] if argv is None else argv)[:4]
    out = build_source_manifest(dm_path, src, download_manifest_path)
    out.to_csv(out_path, index=False)
    print(out[["file", "folder", "rows", "access", "hash_check"]].to_string(index=False))


if __name__ == "__main__":
    main()
