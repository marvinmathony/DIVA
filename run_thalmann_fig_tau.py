"""Headless regeneration of the multi-task journal figure (thalmann_results.ipynb chain 0,12,13,20,33,36,39,42,44) with panel a read
from the temperature-calibrated per-task table final_plots/thalmann_z3_pertask_pooled_tau/ (per_participant_nll_marginal.csv,
nll_means.json). All other panels unchanged. Figures -> final_plots/paper_figs_DIVA/thalmann_tau/; published outputs untouched."""
import json, os
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SRC, DST = "final_plots/thalmann_z3_pertask_pooled/", "final_plots/thalmann_z3_pertask_pooled_tau/"; OUTROOT = "final_plots/paper_figs_DIVA/thalmann_tau"
nb = json.load(open("thalmann_results.ipynb")); code = [''.join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
_orig = plt.Figure.savefig
def _savefig(self, fname, *a, **k):
    fname = str(fname); out = os.path.join(OUTROOT, os.path.relpath(fname, "final_plots") if fname.startswith("final_plots/") else fname)
    os.makedirs(os.path.dirname(out), exist_ok=True); print("saving", out); return _orig(self, out, *a, **k)
plt.Figure.savefig = _savefig; plt.show = lambda *a, **k: None
ns = {}
for i in (0, 12, 13, 20, 33, 36, 39, 42, 44):
    src = "\n".join(l for l in code[i].splitlines() if not l.lstrip().startswith(("%", "!")))
    if i == 44:
        n = src.count(SRC + "per_participant_nll_marginal.csv") + src.count(SRC + "nll_means.json"); assert n == 2, n
        src = src.replace(SRC + "per_participant_nll_marginal.csv", DST + "per_participant_nll_marginal.csv").replace(SRC + "nll_means.json", DST + "nll_means.json")
    print(f"--- cell {i}", flush=True); exec(compile(src, f"cell{i}", "exec"), ns)
print("DONE")
