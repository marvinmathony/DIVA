"""Decoding the environment condition from the canonical models' representations (Fig. 2d)
-> results/synthetic/environment_decoding/env_decoding_canonical.csv.

Representations of the 200 training agents, averaged over trials: DIVA_z (the IDRNN posterior mean after every trial), CPRNN_h (hidden state of
DIVA's CPRNN run with z = 0) and RNN_h (hidden state of the canonical unconstrained RNN). Each is decoded with 5-fold stratified CV
(StratifiedKFold(shuffle, random_state=0); per fold standardisation, PCA to d_z = 1 for the hidden states, multinomial logistic regression
C = 1). The condition labels (lean / standard / rich) are the environment draws of the training simulation's reward generator
(diva.simulate.synthetic.reward_schedule with seed 1 + 1000 D), which depend only on its seeded numpy stream.

Inputs: <models>/dataset{D}/{diva,rnn} (default models/synthetic, the published canonical models), data/processed/dataset{D}/xin_train.npy.
Columns: dataset, model, n_features, latent_dim, accuracy (mean over CV folds), accuracy_sd_over_cv_folds. Compute: CPU, under a minute.

Usage: python analysis/synthetic/environment_decoding.py [--models models/synthetic] [--out ...]
"""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd, torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from diva.data.synthetic import DATASETS_POP
from diva.evaluate import load_run
from diva.paths import DATA, MODELS, RESULTS
from diva.simulate.synthetic import reward_schedule

__all__ = ["env_labels", "representations", "cv_accuracy"]


def env_labels(D): return reward_schedule(1 + 1000 * D)[1]


@torch.no_grad()
def representations(model_dir, rnn_dir, X):
    """Per-trial representations (agent, trial, dim) of the canonical DIVA and RNN [decode_environment_per_seed.{idrnn,common_process,vanilla}_latents].

    Args:
        model_dir (str): canonical DIVA directory.
        rnn_dir (str): canonical RNN directory.
        X (torch.Tensor): inputs (agent, trial, 4).
    Returns:
        dict: DIVA_z, RNN_h, CPRNN_h as np.ndarray.
    """
    m = load_run(model_dir, "diva"); dec = m.decoder; z0 = torch.zeros(X.shape[0], dec.z2h0.in_features)
    h_cp = dec.rnn(torch.cat([X, z0.unsqueeze(1).expand(-1, X.shape[1], -1)], -1), dec.z2h0(z0).unsqueeze(0).contiguous())[0]
    return dict(DIVA_z=m.encoder(X.unsqueeze(1), return_per_timestep=True)[0].squeeze(1).numpy(), RNN_h=load_run(rnn_dir, "rnn")(X)[2].numpy(),
                CPRNN_h=h_cp.numpy())


def cv_accuracy(X, y, pca_dim=None, seed=0):
    """Accuracies (5,) of the 5-fold stratified CV logistic-regression read-out [decode_environment_per_seed.cv_decode]."""
    accs = []
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y):
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        if pca_dim is not None and pca_dim < Xtr.shape[1]: p = PCA(n_components=pca_dim, random_state=seed).fit(Xtr); Xtr, Xte = p.transform(Xtr), p.transform(Xte)
        accs.append(float((LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(Xtr, y[tr]).predict(Xte) == y[te]).mean()))
    return np.array(accs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=str(MODELS / "synthetic")); ap.add_argument("--data", default=str(DATA / "processed"))
    ap.add_argument("--datasets", type=int, nargs="+", default=DATASETS_POP)
    ap.add_argument("--out", default=str(RESULTS / "synthetic/environment_decoding/env_decoding_canonical.csv"))
    a = ap.parse_args(); torch.set_num_threads(1); rows = []
    for D in a.datasets:
        md = Path(a.models) / f"dataset{D}"
        rep = representations(md / "diva", md / "rnn", torch.from_numpy(np.load(Path(a.data) / f"dataset{D}" / "xin_train.npy")).float())
        y, z_dim = env_labels(D), rep["DIVA_z"].shape[-1]
        for name, R in rep.items():
            acc = cv_accuracy(R.mean(axis=1), y, None if name == "DIVA_z" else z_dim)
            rows.append(dict(dataset=D, model=name, n_features=z_dim, latent_dim=R.shape[-1], accuracy=float(acc.mean()), accuracy_sd_over_cv_folds=float(acc.std())))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); pd.DataFrame(rows).to_csv(a.out, index=False)
