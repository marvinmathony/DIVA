"""Headless regeneration of the Dezfouli journal figure (dezfouli_publication_panels.ipynb code cells 0 + 17) with panel a read from the
calibrated full-history table final_plots/dezfouli_z3_full_cont30_tau/per_participant_nll.csv. Panels b/c reuse the published caches
(copied into the new dir). Figures are written to final_plots/paper_figs_DIVA/dezfouli_z3_full_cont30_tau/publication_figure/;
published outputs are untouched."""
import json, os, re, sys
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
NEW_BASE = "final_plots/dezfouli_z3_full_cont30_tau"; OUTROOT = "final_plots/paper_figs_DIVA"
nb = json.load(open("dezfouli_publication_panels.ipynb")); code = [''.join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
_orig_savefig = plt.Figure.savefig
def _savefig(self, fname, *a, **k):
    fname = str(fname); out = os.path.join(OUTROOT, os.path.relpath(fname, "final_plots") if fname.startswith("final_plots/") else fname)
    os.makedirs(os.path.dirname(out), exist_ok=True); print("saving", out); return _orig_savefig(self, out, *a, **k)
plt.Figure.savefig = _savefig; plt.show = lambda *a, **k: None
ns = {}
for i in (0, 17):
    src = "\n".join(l for l in code[i].splitlines() if not l.lstrip().startswith(("%", "!")))
    if i == 0: src = src.replace("BASE_DIR = f'final_plots/dezfouli_z{Z_DIM}_full'", f"BASE_DIR = '{NEW_BASE}'"); assert NEW_BASE in src
    exec(compile(src, f"cell{i}", "exec"), ns)
print("DONE")
