"""Recompute Supplementary Tables S3 and S4 and every number quoted in the text, and check them against the published values.

Usage: python tables/make_tables.py
Writes tables/output/table_S3.csv, table_S4.csv, text_numbers.csv and check.csv. Exit status 1 if a value differs from the paper
without being listed in tables/expected/known_differences.csv.
"""
import importlib, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diva.paths import ROOT, TABLES

__all__ = ["collect", "check"]

MODULES = ["fig2", "fig3", "fig4", "figS1", "figS2", "figS3", "figS4", "figS6", "figS7", "figS9", "figS10"]
FIELDS  = ["n", "statistic", "p", "ci", "bf10"]


def norm(s):
    """Plain-text normal form used for comparison (minus signs, whitespace, thin spaces)."""
    return " ".join(str(s).replace("−", "-").replace(" ", " ").replace(" ", " ").split())


def collect():
    """Run every tables/stats module.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: table rows (one per Table S3/S4 id) and text rows.
    """
    rows, text = [], []
    for m in MODULES:
        mod = importlib.import_module(f"tables.stats.{m}")
        rows += [dict(r, module=m) for r in mod.rows()]
        text += [dict(r, module=m) for r in mod.text_rows()]
    return pd.DataFrame(rows), pd.DataFrame(text)


def check(rows, text):
    """Compare computed values with the paper.

    Args:
        rows (pd.DataFrame): Computed table rows.
        text (pd.DataFrame): Computed text numbers with their expected values.

    Returns:
        pd.DataFrame: One line per differing field, with status 'known' or 'unexpected'.
    """
    exp = pd.concat([pd.read_csv(ROOT / f"tables/expected/table_{t}.csv", dtype=str, keep_default_na=False) for t in ("S3", "S4")])
    known = pd.read_csv(ROOT / "tables/expected/known_differences.csv", dtype=str, keep_default_na=False).set_index("id")["reason"].to_dict()
    got = rows.set_index("id")
    out = [dict(id=i, field="(missing)", paper="", computed="") for i in exp.id if i not in got.index]
    for _, e in exp.iterrows():
        if e.id not in got.index: continue
        out += [dict(id=e.id, field=f, paper=e[f], computed=got.loc[e.id, f]) for f in FIELDS if norm(e[f]) != norm(got.loc[e.id, f])]
    out += [dict(id=r.id, field="value", paper=r.expected, computed=r.value) for r in text.itertuples() if norm(r.expected) != norm(r.value)]
    out = pd.DataFrame(out, columns=["id", "field", "paper", "computed"])
    out["status"] = ["known" if i in known else "unexpected" for i in out.id]
    out["reason"] = [known.get(i, "") for i in out.id]
    return out


if __name__ == "__main__":
    rows, text = collect()
    TABLES.mkdir(parents=True, exist_ok=True)
    for t in ("S3", "S4"): rows[rows.id.str.startswith(t)].sort_values("id").to_csv(TABLES / f"table_{t}.csv", index=False)
    text.to_csv(TABLES / "text_numbers.csv", index=False)
    diff = check(rows, text)
    diff.to_csv(TABLES / "check.csv", index=False)
    print(f"{len(rows)} table rows and {len(text)} text numbers recomputed; "
          f"{(diff.status == 'unexpected').sum()} unexpected and {(diff.status == 'known').sum()} known differences (tables/output/check.csv).")
    sys.exit(int((diff.status == "unexpected").any()))
