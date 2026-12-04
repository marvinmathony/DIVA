"""Network architectures (paper names; original class names in brackets).

    CPRNN          [Decoder]               common-process RNN: GRU over (input, z), initial state h0 = W z + b, softmax policy
    LookupEncoder  [LookupEncoderZ]        step 1: one free embedding z_i per training participant
    Step1Model     [LatentRNNz]            step 1: lookup embeddings + CPRNN, trained jointly
    IDRNN          [IDRNN]                 step-2 encoder q(z | history) -> (mu, log sigma^2)
    DIVA           [LatentRNN_secondstep]  step 2: IDRNN encoder + the frozen step-1 CPRNN (and frozen step-1 task embedding)
    RNN            [AblatedRNN]            unconstrained GRU baseline (zero initial state, reset at every block)

Attribute names, construction order and the unused CPRNN sub-modules are those of the original code: the published checkpoints load with
strict=True only with these state-dict keys, and the construction order fixes the seeded initialisation of every retrain.
Inputs are padded with -100 where a block has no trial; block-structured data are (participant, block, trial, feature).
"""
import torch, torch.nn as nn

__all__ = ["make_task_embedding", "CPRNN", "LookupEncoder", "Step1Model", "IDRNN", "DIVA", "RNN"]


def make_task_embedding(n_tasks, dim):
    """Learned per-task context vector (init N(0, 0.1^2)) appended to the CPRNN / RNN input at every trial; None without tasks."""
    if n_tasks is None or dim == 0: return None
    emb = nn.Embedding(n_tasks, dim); nn.init.normal_(emb.weight, 0.0, 0.1)
    return emb


def _append_task(x, emb, task_ids, b):
    """Concatenate the task embedding of block b to every trial.

    Args:
        x (torch.Tensor): block input (batch, trial, in_dim).
        emb (nn.Embedding or None): task embedding.
        task_ids (torch.Tensor or None): task id of every block (block,).
        b (int): block index.
    Returns:
        torch.Tensor: (batch, trial, in_dim + task_emb_dim), or x unchanged without task embedding / task ids.
    """
    if emb is None or task_ids is None: return x
    return torch.cat([x, emb(task_ids[b].long()).unsqueeze(0).unsqueeze(0).expand(x.size(0), x.size(1), -1)], dim=-1)


class CPRNN(nn.Module):
    """Common-process RNN [Decoder]: GRU over the trial inputs concatenated with z; initial state z2h0(z).

    z2h0_mlp and z_lin are never used in the forward pass. They stay because they are part of every published state dict and their
    initialisation consumes random numbers before the step-2 encoder is built (removing them would change every seeded retrain).
    """
    def __init__(self, in_dim, z_dim, hid, A=2):
        super().__init__()
        self.rnn      = nn.GRU(in_dim + z_dim, hid, batch_first=True)
        self.lin      = nn.Linear(hid, A)
        self.z2h0     = nn.Linear(z_dim, hid)
        self.z2h0_mlp = nn.Sequential(nn.Linear(z_dim, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())   # unused
        self.z_lin    = nn.Linear(hid, hid)                                                                                                 # unused

    def forward(self, x, z, hidden=None):
        """Policy logits.

        Args:
            x (torch.Tensor): inputs (batch, trial, in_dim).
            z (torch.Tensor): latent (batch, z_dim) shared by all trials, or one latent per trial (batch, trial, z_dim) (step 2.5).
            hidden (torch.Tensor, optional): initial state (1, batch, hid); default z2h0(z), with the first trial's z if z is per trial.
        Returns:
            tuple: logits (batch, trial, A) and final state (1, batch, hid).
        """
        z_seq, z0 = (z, z[:, 0]) if z.dim() == 3 else (z.unsqueeze(1).expand(-1, x.size(1), -1), z)
        if hidden is None: hidden = self.z2h0(z0).unsqueeze(0).contiguous()
        out, hidden = self.rnn(torch.cat([x, z_seq], -1), hidden)
        return self.lin(out), hidden


class LookupEncoder(nn.Module):
    """Step-1 embeddings [LookupEncoderZ]: a free z_i ~ N(0, I) (initialisation) per training participant."""
    def __init__(self, n_participants, z_dim):
        super().__init__()
        self.embed = nn.Embedding(n_participants, z_dim); nn.init.normal_(self.embed.weight, mean=0.0, std=1.0)

    def forward(self, idx):
        """idx (torch.Tensor): participant indices (batch,) -> z (batch, z_dim)."""
        return self.embed(idx.long().view(-1))


class Step1Model(nn.Module):
    """Step 1 [LatentRNNz]: lookup embeddings feeding the CPRNN; the CPRNN restarts from z2h0(z) at every block."""
    def __init__(self, encoder, decoder, n_tasks=None, task_emb_dim=0):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.task_embedding = make_task_embedding(n_tasks, task_emb_dim)
        self._task_ids = None

    def set_task_ids(self, task_ids): self._task_ids = task_ids

    def append_task(self, x, b): return _append_task(x, self.task_embedding, self._task_ids, b)

    def forward(self, ids, x):
        """Args:
            ids (torch.Tensor): participant indices (batch,).
            x (torch.Tensor): inputs (batch, trial, in_dim) or block-structured (batch, block, trial, in_dim).
        Returns:
            tuple: logits (x.shape[:-1] + (A,)) and z (batch, z_dim).
        """
        z = self.encoder(ids)
        if x.dim() == 3: return self.decoder(self.append_task(x, 0), z)[0], z
        return torch.stack([self.decoder(self.append_task(x[:, b], b), z)[0] for b in range(x.size(1))], dim=1), z


class IDRNN(nn.Module):
    """Step-2 encoder: GRU over a participant's history -> Gaussian posterior (mu, log sigma^2) over z.

    Three variants, fixed per published model family by two flags:
        continuous_encoder=True, pack_padding=True   one GRU pass over the participant's real trials only (padding skipped); the published
                                                     method (Dezfouli and multi-task t0/t2 held-out models, joint 3-task model)
        continuous_encoder=True, pack_padding=False  one GRU pass over all blocks, padding rows zeroed and run through the recurrence
                                                     (multi-task restless t1 held-out models: no padding, identical to the packed path;
                                                     canonical multi-task models)
        continuous_encoder=False                     every block encoded separately, the posterior read from the last block (synthetic:
                                                     single block, identical to the packed path; canonical Dezfouli models)
    """
    def __init__(self, in_dim, z_dim, hid=128, n_tasks=None, task_emb_dim=0, continuous_encoder=False, pack_padding=False):
        super().__init__()
        self.task_emb_dim, self.continuous_encoder, self.pack_padding = task_emb_dim, continuous_encoder, pack_padding
        self.task_embedding = make_task_embedding(n_tasks, task_emb_dim)
        self._task_ids = None
        self.block_encoder = nn.GRU(in_dim + task_emb_dim, hid, batch_first=True)
        self.mu_head       = nn.Linear(hid, z_dim)
        self.logvar_head   = nn.Linear(hid, z_dim)
        nn.init.constant_(self.logvar_head.bias, -2.0)

    def set_task_ids(self, task_ids): self._task_ids = task_ids

    def _heads(self, h): return self.mu_head(h), self.logvar_head(h).clamp(-10, 5)

    def forward(self, blocks, return_per_timestep=True):
        """Posterior over z.

        Args:
            blocks (torch.Tensor): history (batch, block, trial, in_dim), -100 = padding.
            return_per_timestep (bool): True -> posterior after every position, False -> posterior after the last real trial.
        Returns:
            tuple: mu, logvar, each (batch, block, trial, z_dim) or (batch, z_dim). Padding positions carry the preceding real trial's state.
        """
        B, B_blk, T, d = blocks.shape
        x = blocks.view(B * B_blk, T, d)
        valid = (x != -100.0).any(dim=-1)                                                                          # (B*B_blk, T)
        if self.task_embedding is not None and self._task_ids is not None:
            tid = self._task_ids.to(x.device)[:B_blk].unsqueeze(0).expand(B, -1).reshape(B * B_blk)
            x = torch.cat([x, self.task_embedding(tid).unsqueeze(1).expand(-1, T, -1)], dim=-1)

        if self.continuous_encoder and self.pack_padding:
            valid_flat = valid.reshape(B, B_blk * T); x_cont = x.reshape(B, B_blk * T, -1); L_full = B_blk * T
            lengths = valid_flat.sum(1); L_max = int(lengths.max().clamp(min=1))
            order = torch.argsort((~valid_flat).to(torch.int8), dim=1, stable=True)                               # real rows first, order kept
            x_packed = torch.gather(x_cont, 1, order.unsqueeze(-1).expand(-1, -1, x_cont.shape[-1]))[:, :L_max]
            packed = nn.utils.rnn.pack_padded_sequence(x_packed, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
            out_p, h_n = self.block_encoder(packed)
            if not return_per_timestep: return self._heads(h_n[-1])
            out_unp, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=L_max)           # (B, L_max, hid)
            k = torch.arange(L_max, device=x.device).unsqueeze(0); m = k < lengths.unsqueeze(1)
            out_full = out_unp.new_zeros(B, L_full, out_unp.shape[-1]); bi = torch.arange(B, device=x.device).unsqueeze(1).expand(-1, L_max)
            out_full[bi[m], order[:, :L_max][m]] = out_unp[m]
            pos = torch.arange(L_full, device=x.device).unsqueeze(0).expand(B, -1)
            last_real = torch.cummax(torch.where(valid_flat, pos, torch.full_like(pos, -1)), dim=1).values
            h = torch.where((last_real >= 0).unsqueeze(-1), out_full.gather(1, last_real.clamp(min=0).unsqueeze(-1).expand(-1, -1, out_full.shape[-1])),
                            torch.zeros_like(out_full)).view(B, B_blk, T, -1)
            return self._heads(h)

        if self.continuous_encoder:
            valid_flat = valid.reshape(B, B_blk * T)
            out, _ = self.block_encoder(x.reshape(B, B_blk * T, -1) * valid_flat.unsqueeze(-1).float())        # padding zeroed
            if return_per_timestep: return self._heads(out.view(B, B_blk, T, -1))
            last = B_blk * T - 1 - valid_flat.flip(dims=[1]).long().argmax(dim=1)
            last = torch.where(valid_flat.any(dim=-1), last, torch.zeros_like(last))
            return self._heads(out[torch.arange(B, device=out.device), last])

        out, _ = self.block_encoder(x)                                                                             # (B*B_blk, T, hid)
        if return_per_timestep: return self._heads(out.view(B, B_blk, T, -1))
        last = T - 1 - valid.flip(dims=[1]).long().argmax(dim=1)
        last = torch.where(valid.any(dim=-1), last, torch.zeros_like(last))
        return self._heads(out[torch.arange(B * B_blk, device=x.device), last].view(B, B_blk, -1)[:, -1, :])   # last block only


class DIVA(nn.Module):
    """Step-2 model [LatentRNN_secondstep]: the IDRNN encoder supplies z to the frozen step-1 CPRNN.

    Args:
        encoder (IDRNN): encoder.
        decoder (CPRNN): step-1 CPRNN (frozen during step 2).
        task_embedding (nn.Embedding, optional): step-1 task embedding (frozen during step 2).
        reinit_decoder_per_block (bool): restart the CPRNN from z2h0(z) at every block (human data) instead of carrying its state over.
    """
    def __init__(self, encoder, decoder, task_embedding=None, reinit_decoder_per_block=False):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.task_embedding = task_embedding
        self.reinit_decoder_per_block = reinit_decoder_per_block
        self.return_per_timestep = False      # True only during step 2.5: the CPRNN then sees the causal per-trial posterior mean
        self._task_ids = None

    def set_task_ids(self, task_ids):
        self._task_ids = task_ids
        self.encoder.set_task_ids(task_ids)

    def append_task(self, x, b): return _append_task(x, self.task_embedding, self._task_ids, b)

    def forward(self, xenc, blocks):
        """Args:
            xenc (torch.Tensor): encoder input (batch, block, trial, enc_in_dim).
            blocks (torch.Tensor): CPRNN input (batch, block, trial, in_dim).
        Returns:
            tuple: logits (batch, block, trial, A), mu and logvar ((batch, z_dim), or (batch, block, trial, z_dim) if return_per_timestep).
        """
        mu, logvar = self.encoder(xenc, return_per_timestep=self.return_per_timestep)
        h, logits = None, []
        for b in range(blocks.size(1)):
            if self.reinit_decoder_per_block and b > 0: h = None
            out, h = self.decoder(self.append_task(blocks[:, b], b), mu[:, b] if mu.dim() == 4 else mu, hidden=h)
            logits.append(out)
        return torch.stack(logits, dim=1), mu, logvar


class _RNNCore(nn.Module):
    """[AblatedDecoder] GRU with a fixed zero initial state (buffer h0, part of the state dict) and a linear read-out."""
    def __init__(self, in_dim, hid, A=2):
        super().__init__()
        self.register_buffer('h0', torch.zeros(1, 1, hid))
        self.rnn = nn.GRU(in_dim, hid, batch_first=True)
        self.lin = nn.Linear(hid, A)

    def forward(self, x):
        out, hid = self.rnn(x, self.h0.expand(1, x.size(0), -1).contiguous())
        return self.lin(out), hid, out


class RNN(nn.Module):
    """Unconstrained RNN baseline [AblatedRNN]; restarts from zero at every block."""
    def __init__(self, hid, in_dim=2, A=2, n_tasks=None, task_emb_dim=0):
        super().__init__()
        self.in_dim = in_dim
        self.dec = _RNNCore(in_dim, hid, A)
        self.task_embedding = make_task_embedding(n_tasks, task_emb_dim)
        self._task_ids = None

    def set_task_ids(self, task_ids): self._task_ids = task_ids

    def append_task(self, x, b): return _append_task(x, self.task_embedding, self._task_ids, b)

    def forward(self, x):
        """Args:
            x (torch.Tensor): inputs (batch, trial, in_dim) or block-structured (batch, block, trial, in_dim).
        Returns:
            tuple: logits (x.shape[:-1] + (A,)), final states ((1, batch, hid), or (block, batch, hid)) and hidden states (x.shape[:-1] + (hid,)).
        """
        if x.dim() == 3: return self.dec(self.append_task(x, 0))
        logits, final, h = zip(*[self.dec(self.append_task(x[:, b], b)) for b in range(x.size(1))])
        return torch.stack(logits, 1), torch.stack(final, 1).squeeze(0), torch.stack(h, 1)
