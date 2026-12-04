"""Participant tables of the multi-task data: results/multitask/traits/trait_targets.csv (Fig. 4b, 4c, S6c, S7, Tables S3/S4) and
results/multitask/demographics/participants.csv (Methods, cohort masks of Figs. S6, S7).

Traits: diva.data.multitask.load_traits (corrected questionnaire scoring; working memory = mean of two repetitions per span, composite = mean of
spans). The four CFA factor scores (AxDep, posMood, negMood, Exp) are session-1 factor scores of the source study, from
CFA_compound_questionnaire_factors_s1.csv, provided by the original authors (computable from their OSF data and scripts, see data/README.md):
if the file is in data/raw/, the columns are computed
from it; otherwise they are taken over from the existing traits file (--cfa_from, default the shipped results/multitask/traits/trait_targets.csv).
Demographics: has_s1 / has_s2 from diva.data.multitask.cohort; age = session-1 questionnaire value, else session 2, with participant 60's
session-1 entry 339 replaced by the session-2 value 39; sex_code = Sex_0 (session 1, else session 2).

Inputs:  data/raw/finalQuestionnaireDataSession{1,2}.csv, wm-performance.csv, the task CSVs (cohort), optionally CFA_compound_questionnaire_factors_s1.csv.
Compute: CPU, seconds.
Usage:   python analysis/multitask/participants.py [--out results/multitask] [--cfa_from results/multitask/traits/trait_targets.csv]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from diva.data.multitask import load_traits
from diva.paths import RAW
from analysis.multitask.common import MT, TRAITS, participants

__all__ = ["traits", "demographics", "main"]

CFA = ["AxDep", "posMood", "negMood", "Exp"]

def traits(subids, cfa_from):
    """The 14 targets in the column order of trait_targets.csv (subid first)."""
    tg = load_traits(subids)
    if not set(CFA) <= set(tg.columns): tg = tg.join(pd.read_csv(cfa_from, float_precision="round_trip").set_index("subid")[CFA].reindex(subids))
    return tg[TRAITS].rename_axis("subid").reset_index()

def demographics(p):
    """subid, has_s1, has_s2, age, age_source, sex_code for the cohort p (subid, has_s1, has_s2)."""
    q1, q2 = (pd.read_csv(RAW / f"finalQuestionnaireDataSession{s}.csv").set_index("ID") for s in (1, 2))
    in1 = p.subid.isin(q1.index)
    age = p.subid.map(q1.age).where(in1, p.subid.map(q2.age)); src = in1.map({True: "session1", False: "session2"})
    bad = age > 120                                         # participant 60: session-1 entry 339, session 2 says 39
    age[bad], src[bad] = p.subid[bad].map(q2.age), "session2 (session-1 entry " + age[bad].astype(int).astype(str) + ")"
    sex = p.subid.map(q1.Sex_0).where(in1, p.subid.map(q2.Sex_0))
    return p.assign(age=age.astype(int), age_source=src, sex_code=sex.astype(int))

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(MT)); ap.add_argument("--cfa_from", default=str(MT / "traits" / "trait_targets.csv"))
    a = ap.parse_args(argv); out = Path(a.out); p = participants()
    (out / "traits").mkdir(parents=True, exist_ok=True); (out / "demographics").mkdir(parents=True, exist_ok=True)
    traits(p.subid.values, a.cfa_from).to_csv(out / "traits" / "trait_targets.csv", index=False)
    demographics(p).to_csv(out / "demographics" / "participants.csv", index=False)

if __name__ == "__main__":
    main()
