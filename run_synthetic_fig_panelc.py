"""Headless regeneration of the synthetic journal figure (synthetic_publication_panels.ipynb code cells 0 + 12) after switching panel c to the
median-|r| dataset (DS_C = 100). Output -> final_plots/paper_figs_DIVA/synthetic_panelc_median/ (published outputs untouched)."""
import json, os
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUTROOT = "final_plots/paper_figs_DIVA/synthetic_panelc_median"
nb = json.load(open("synthetic_publication_panels.ipynb")); code = [''.join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
_orig = plt.Figure.savefig
def _savefig(self, fname, *a, **k):
    fname = str(fname); out = os.path.join(OUTROOT, os.path.relpath(fname, "final_plots") if fname.startswith("final_plots/") else fname)
    os.makedirs(os.path.dirname(out), exist_ok=True); print("saving", out); return _orig(self, out, *a, **k)
plt.Figure.savefig = _savefig; plt.show = lambda *a, **k: None
ns = {}
for i in (0, 12):
    src = "\n".join(l for l in code[i].splitlines() if not l.lstrip().startswith(("%", "!")))
    print(f"--- cell {i}", flush=True); exec(compile(src, f"cell{i}", "exec"), ns)
print("DONE")
