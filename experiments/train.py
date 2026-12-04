"""Train one DIVA or RNN model (one seed) into a run directory (the entry point that trained every model of the paper).

Data directory (--data_dir) layout, as written by the data-preparation scripts:
    xin_{train,test}.npy             inputs (P, [block,] trial, in_dim), -100 = padding
    c_{train,test}.npy               choices (P, [block,] trial), -100 = padding
    choice_one_hot_{train,test}.npy  (P, [block,] trial, A); only A is read, and the one-hot choices for the legacy synthetic trainers
    pA_{train,test}.npy              synthetic only: generative p(arm 0) (P, trial); read by the legacy full-cohort trainer only
    task_ids_per_block.npy           multi-task only: task id of every block (block,)
    xin_enc_train.npy                optional separate encoder input (ignored with --same_enc_dec True)

Run directory (--run_dir; naming scheme of every published pool: experiments/README.md):
    config.json                      all flags, model_config (architecture), cv_selected_epoch, cv_val_loss, cv_val_nll, step-1 specificity
    frozen_decoder/policy_model.pt   step-1 model (lookup embeddings + CPRNN + task embedding)
    step1_z_lookup.npy               step-1 embeddings (n_train, d_z)
    checkpoints/epochNNNN.pt         final model every 100 epochs and at the selected epoch (after step 2.5 if run; the step-2 state is kept as
                                     epochNNNN_pre_step25.pt); the legacy synthetic trainers also save epoch 1
    loss/epoch_NNNN.npy              training loss at the saved epochs;  z_std_curve.npy  inner-CV spread of mu per epoch

Training paths (as published):
    human data (--dgp dezfouli|multitask), and synthetic data with --fold: step 1 selected on training loss, step-2 epochs chosen by inner
        3-fold CV and refitted on all training participants (optional step 2.5); RNN epochs chosen by inner 3-fold CV and refitted.
        --no_inner_cv True skips the CV and trains --epochs (within-participant-split arm, Fig. S1).
    synthetic data without --fold (full-cohort models of Fig. 2c-e): the legacy trainers. Step 1 then selects on ground truth (KL to the
        generative policy and accuracy on the separately simulated test agents; see diva.train.train_step1_legacy); step 2 and the RNN train
        for --epochs. Pass --inner_cv True to use the inner-CV path instead.
Random numbers are drawn in the original order (including the initialisation of model objects the original built but did not use), so a
CPU retrain with the same seed reproduces the original's weights; GPU runs are not bitwise reproducible (no cuDNN determinism, as published).

Example: python experiments/train.py --seed 200 --fold 0 --dgp dezfouli --data_dir data/processed/dezfouli/fold0 \
             --run_dir runs/dezfouli/heldout_z8/diva/fold0/seed_200 --latent True --same_enc_dec True --continuous_encoder True \
             --hp_json experiments/dezfouli/hyperparameters/per_fold/diva/fold0.json --z 8
"""
import argparse, copy, json, os, random, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diva.paths import DATA
from diva.models import CPRNN, LookupEncoder, Step1Model, IDRNN, DIVA, RNN
from diva.train import (train_step1, train_step1_legacy, step1_specificity, train_step2, inner_cv_step2, train_step2_5, train_rnn,
                        inner_cv_rnn)

__all__ = ["parser", "main"]

HUMAN = ("dezfouli", "multitask")


def parser():
    b = lambda s: s.lower() == "true"
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--latent", type=b, default=False, help="True: DIVA (steps 1, 2 [, 2.5]); False: RNN")
    ap.add_argument("--dgp", default=None, choices=[None, *HUMAN, "thalmann"], help="dezfouli, multitask (= thalmann) or omitted (synthetic)")
    ap.add_argument("--dataset_id", type=int, default=0, help="synthetic dataset id (default data directory only)")
    ap.add_argument("--fold", type=int, default=None, help="outer fold (default data directory; synthetic: selects the inner-CV path)")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--run_dir", required=True, help="output directory, e.g. runs/dezfouli/heldout_z8/diva/fold0/seed_200 (experiments/README.md)")
    ap.add_argument("--z", type=int, default=1, help="d_z")
    ap.add_argument("--lmbd", type=float, default=1., help="weight of the distillation term in step 2")
    ap.add_argument("--hidden", type=int, default=8, help="CPRNN / RNN hidden units")
    ap.add_argument("--enc_hidden", type=int, default=None, help="IDRNN hidden units (default --hidden)")
    ap.add_argument("--epochs", type=int, default=10000, help="step-2 epochs (maximum for the inner CV) or RNN epochs")
    ap.add_argument("--step1_epochs", type=int, default=None, help="step-1 epochs (default --epochs)")
    ap.add_argument("--step2_5_epochs", type=int, default=0, help="step-2.5 epochs (0 = no step 2.5)")
    ap.add_argument("--step2_5_lr", type=float, default=5e-4)
    ap.add_argument("--same_enc_dec", type=b, default=False, help="encoder reads the CPRNN input (ignore xin_enc_*.npy)")
    ap.add_argument("--continuous_encoder", type=b, default=False, help="IDRNN carries its state across blocks")
    ap.add_argument("--pack_padding", type=b, default=False, help="IDRNN skips padding rows (with --continuous_encoder)")
    ap.add_argument("--step1_from", default=None, help="reuse the step 1 of this finished run; only step 2 (and 2.5) is trained")
    ap.add_argument("--task_emb_dim", type=int, default=0, help="task embedding size (multi-task data only)")
    ap.add_argument("--block_weight_mode", default="task0_zero", choices=["task0_zero", "uniform"],
                    help="multi-task step-2 NLL weights per block: uniform = every block equally; task0_zero = 2-armed blocks (task 0) weight 0")
    ap.add_argument("--no_inner_cv", type=b, default=False, help="skip the inner CV and train --epochs (inner-CV path only)")
    ap.add_argument("--inner_cv", type=b, default=None, help="force the inner-CV (True) or legacy (False) path; default as published")
    ap.add_argument("--hp_json", default=None, help="take HPs from a winner ('winner') or canonical spec ('hp') JSON; flags given explicitly win")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap


def _default_data(a):
    fold = f"/fold{a.fold}" if a.fold is not None else ""
    return f"{'multitask/s2' if a.dgp == 'multitask' else a.dgp}{fold}" if a.dgp else f"dataset{a.dataset_id}{fold}"


def _load(d, name, dev):
    return torch.from_numpy(np.load(os.path.join(d, f"{name}.npy"), allow_pickle=True)).float().to(dev)


def main(argv=None):
    ap = parser(); hp_json = ap.parse_known_args(argv)[0].hp_json
    if hp_json: d = json.load(open(hp_json)); ap.set_defaults(**(d.get("winner") or d["hp"]))
    a = ap.parse_args(argv)
    if a.dgp == "thalmann": a.dgp = "multitask"
    if a.step1_epochs is None: a.step1_epochs = a.epochs
    if a.enc_hidden is None: a.enc_hidden = a.hidden
    human, dev = a.dgp in HUMAN, torch.device(a.device)
    inner_cv = (human or a.fold is not None) if a.inner_cv is None else a.inner_cv
    data_dir, run_dir = a.data_dir or str(DATA / "processed" / _default_data(a)), a.run_dir

    X, y, Xte, yte = _load(data_dir, "xin_train", dev), _load(data_dir, "c_train", dev).long(), _load(data_dir, "xin_test", dev), _load(data_dir, "c_test", dev)
    A = np.load(os.path.join(data_dir, "choice_one_hot_train.npy"), mmap_mode="r").shape[-1]
    enc_path = os.path.join(data_dir, "xin_enc_train.npy")
    Xenc = _load(data_dir, "xin_enc_train", dev) if human and os.path.exists(enc_path) and not a.same_enc_dec else X
    in_dim, enc_in_dim = X.shape[-1], Xenc.shape[-1]
    task_emb_dim = a.task_emb_dim if a.dgp == "multitask" else 0
    task_ids = n_tasks = None
    if a.dgp == "multitask":
        task_ids = torch.from_numpy(np.load(os.path.join(data_dir, "task_ids_per_block.npy"))).long().to(dev); n_tasks = int(task_ids.max()) + 1
    dec_in_dim = in_dim + task_emb_dim

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    for sub in ("checkpoints", "loss", "frozen_decoder"): os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    ckpt_dir, loss_dir = os.path.join(run_dir, "checkpoints"), os.path.join(run_dir, "loss")
    reinit = a.dgp in HUMAN       # human data: the CPRNN restarts from z2h0(z) at every block
    cfg = {**vars(a), "data_dir": data_dir, "run_dir": run_dir, "step1_epochs": a.step1_epochs, "enc_hidden": a.enc_hidden, "z_dim": a.z, "A": A,
           "in_dim": in_dim, "inner_cv": inner_cv,
           "model_config": {"in_dim": in_dim, "dec_in_dim": dec_in_dim, "enc_in_dim": enc_in_dim if human else in_dim, "z_dim": a.z, "hidden": a.hidden,
                            "enc_hidden": a.enc_hidden, "A": A, "n_participants_train": X.shape[0], "n_participants_test": Xte.shape[0],
                            "model_type": "IDRNN" if a.latent else "Vanilla", "task_emb_dim": task_emb_dim, "n_tasks": n_tasks,
                            "pack_padding": a.pack_padding, "reinit_decoder_per_block": reinit, "continuous_encoder": a.continuous_encoder}}
    dump = lambda: json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    dump()
    block_weights = None
    if a.dgp == "multitask": block_weights = torch.ones_like(task_ids, dtype=torch.float) if a.block_weight_mode == "uniform" else (task_ids > 0).float()

    if not a.latent:
        make = lambda: RNN(a.hidden, dec_in_dim, A, n_tasks=n_tasks, task_emb_dim=task_emb_dim).to(dev)
        model = make()        # the original built (and seeded) this model also on the inner-CV path, where it stays unused
        if task_ids is not None: model.set_task_ids(task_ids)
        if not inner_cv:
            y1h = torch.argmax(_load(data_dir, "choice_one_hot_train", dev), dim=-1)
            train_rnn(model, X, y1h, a.epochs, checkpoint_dir=ckpt_dir, loss_dir=loss_dir, save_first=True); return
        def make_t():
            m = make()
            if task_ids is not None: m.set_task_ids(task_ids)
            return m
        if a.no_inner_cv: n_ep = cfg["cv_selected_epoch"] = a.epochs; cfg["no_inner_cv"] = True
        else:
            cv = inner_cv_rnn(make_t, X, y, a.epochs); n_ep = cfg["cv_selected_epoch"] = cv["selected_epoch"]; cfg["cv_val_loss"] = float(cv["val_loss"][n_ep - 1])
        dump()
        model = make_t(); train_rnn(model, X, y, n_ep, checkpoint_dir=ckpt_dir, loss_dir=loss_dir)
        torch.save(model.state_dict(), os.path.join(ckpt_dir, f"epoch{n_ep:04d}.pt")); return

    # ---- step 1 ----
    ids = torch.arange(X.shape[0], device=dev)
    step1 = Step1Model(LookupEncoder(X.shape[0], a.z), CPRNN(dec_in_dim, a.z, a.hidden, A), n_tasks=n_tasks, task_emb_dim=task_emb_dim).to(dev)
    if task_ids is not None: step1.set_task_ids(task_ids)
    if a.step1_from:
        step1.load_state_dict(torch.load(os.path.join(a.step1_from, "frozen_decoder", "policy_model.pt"), map_location=dev))
        z = torch.from_numpy(np.load(os.path.join(a.step1_from, "step1_z_lookup.npy"))).float().to(dev)
        assert torch.allclose(z, step1.encoder.embed.weight.detach(), atol=1e-5), "step-1 lookup file and checkpoint disagree"
    else:
        if inner_cv: train_step1(step1, ids, X, y, a.step1_epochs)
        else:
            y1h, yte1h = torch.argmax(_load(data_dir, "choice_one_hot_train", dev), dim=-1), torch.argmax(_load(data_dir, "choice_one_hot_test", dev), dim=-1)
            train_step1_legacy(step1, ids, X, y1h, torch.arange(Xte.shape[0], device=dev), Xte, yte1h, _load(data_dir, "pA_train", dev), _load(data_dir, "pA_test", dev),
                               a.step1_epochs)
        with torch.no_grad(): z = step1.encoder(ids)
    spec, matched, mismatched = step1_specificity(step1, ids, X, y, z, a.seed)
    cfg.update(step1_specificity=spec, step1_matched_nll=matched, step1_mismatched_nll=mismatched); dump()
    np.save(os.path.join(run_dir, "step1_z_lookup.npy"), z.detach().cpu().numpy())

    # ---- step 2 ----
    # Built here because the original did, although only the legacy path trains it: its initialisation is part of the seeded random stream.
    encoder = IDRNN(enc_in_dim, a.z, hid=a.enc_hidden, n_tasks=n_tasks, task_emb_dim=task_emb_dim, continuous_encoder=a.continuous_encoder,
                    pack_padding=a.pack_padding)
    decoder = copy.deepcopy(step1.decoder)
    torch.save(step1.state_dict(), os.path.join(run_dir, "frozen_decoder", "policy_model.pt"))
    for p in decoder.parameters(): p.requires_grad = False
    task_emb = None
    if task_ids is not None and step1.task_embedding is not None:
        task_emb = copy.deepcopy(step1.task_embedding)
        for p in task_emb.parameters(): p.requires_grad = False
    def make():
        m = DIVA(IDRNN(enc_in_dim, a.z, hid=a.enc_hidden, n_tasks=n_tasks, task_emb_dim=task_emb_dim, continuous_encoder=a.continuous_encoder,
                       pack_padding=a.pack_padding), decoder, task_emb, reinit_decoder_per_block=reinit)
        if task_ids is not None: m.set_task_ids(task_ids)
        return m.to(dev)
    four = lambda t: t.unsqueeze(1) if X.dim() == 3 else t
    xenc, blocks, y4 = four(Xenc), four(X), four(y)

    if not inner_cv:
        model = DIVA(encoder, decoder, task_emb, reinit_decoder_per_block=reinit).to(dev)
        if task_ids is not None: model.set_task_ids(task_ids)
        train_step2(model, xenc, xenc, y4, z, a.epochs, a.lmbd, checkpoint_dir=ckpt_dir, loss_dir=loss_dir, save_first=True); return

    if a.no_inner_cv: n_ep = cfg["cv_selected_epoch"] = a.epochs; cfg["no_inner_cv"] = True
    else:
        cv = inner_cv_step2(make, xenc, blocks, y4, z, a.epochs, a.lmbd, block_weights)
        n_ep = cfg["cv_selected_epoch"] = cv["selected_epoch"]
        cfg.update(cv_val_loss=float(cv["val_loss"][n_ep - 1]), cv_val_nll=float(cv["val_nll"][n_ep - 1]), cv_z_std_final=float(cv["val_z_std"][n_ep - 1]))
        np.save(os.path.join(run_dir, "z_std_curve.npy"), cv["val_z_std"])
    dump()
    model = make()
    train_step2(model, xenc, blocks, y4, z, n_ep, a.lmbd, block_weights, checkpoint_dir=ckpt_dir, loss_dir=loss_dir)
    final = os.path.join(ckpt_dir, f"epoch{n_ep:04d}.pt"); torch.save(model.state_dict(), final)
    if a.step2_5_epochs > 0:
        torch.save(model.state_dict(), os.path.join(ckpt_dir, f"epoch{n_ep:04d}_pre_step25.pt"))
        losses = train_step2_5(model, xenc, blocks, y4, a.step2_5_epochs, lr=a.step2_5_lr, block_weights=block_weights)
        torch.save(model.state_dict(), final)
        cfg.update(step2_5_final_nll=float(losses[-1])); dump()


if __name__ == "__main__":
    main()
