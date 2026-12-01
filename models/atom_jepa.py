"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from atom_jepa import AtomJEPA
from models.readouts import build_readout


class Conformers(Dataset):
    """One molecule per item. Files hold pos [N, 3] (prepare_data.py) or [K, N, 3] (make_conformers.py).

    sample=True (training) returns one random conformer per visit, a different one each epoch.
    sample=False (evaluation) returns all of the molecule's conformers as a list."""
    def __init__(self, frame, folder, targets, sample):
        self.frame, self.folder, self.sample = frame.reset_index(drop=True), folder, sample
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        with np.load(self.folder / f'{self.frame.iloc[i].key}.npz') as d:
            z, pos = torch.tensor(d['z'], dtype=torch.long), torch.tensor(d['pos'], dtype=torch.float32)
        pos = pos[None] if pos.ndim == 2 else pos
        y = torch.tensor(self.y[i])
        if self.sample:
            return {'atomic_numbers': z, 'node_coordinates': pos[torch.randint(len(pos), ()).item()], 'y': y}
        return [{'atomic_numbers': z, 'node_coordinates': p} for p in pos], y


class AtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        k = cfg.get('num_conformers', 1)
        self.cfg = cfg
        self.folder = data_dir / ('conformers' if k == 1 else f'conformers_{k}')
        if not self.folder.is_dir():
            raise FileNotFoundError(f'{self.folder} not found; make it with: '
                                    f'python make_conformers.py --data {data_dir} --num-conformers {k}')
        # Three strategies: full fine-tuning (both false/0), readout only (freeze_encoder), and
        # LP-FT (freeze_epochs > 0). freeze_encoder would make an unfreeze schedule meaningless.
        if cfg.freeze_epochs < 0:
            raise ValueError(f'model.freeze_epochs must be >= 0, got {cfg.freeze_epochs}')
        if cfg.freeze_encoder and cfg.freeze_epochs > 0:
            raise ValueError('model.freeze_encoder=true freezes the encoder for the whole run; '
                             'drop model.freeze_epochs, or set freeze_encoder=false for LP-FT')
        self.encoder = AtomJEPA.from_pretrained(cfg.checkpoint, device=device,
                                                precision=cfg.precision, cuequivariance=False,
                                                compile=cfg.get('compile', False))  # CUDA only
        self.encoder.set_grad_checkpointing(not cfg.freeze_encoder)  # Only active while gradients flow.
        self.set_encoder_frozen(cfg.freeze_encoder or cfg.freeze_epochs > 0)
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    def set_encoder_frozen(self, frozen):
        self.encoder_frozen = frozen
        self.encoder.requires_grad_(not frozen)

    def on_epoch_start(self, epoch):
        """Train only the readout for the first freeze_epochs epochs, then the whole model.

        Returns the phase, which finetune.py writes to history.jsonl. The optimizer is built once
        with both parameter groups; a frozen encoder has no gradients, so AdamW skips it."""
        if not self.cfg.freeze_encoder:
            was_frozen = self.encoder_frozen
            self.set_encoder_frozen(epoch <= self.cfg.freeze_epochs)
            if was_frozen and not self.encoder_frozen:
                print(f'Epoch {epoch}: unfreezing the encoder after '
                      f'{self.cfg.freeze_epochs} readout-only epochs', flush=True)
        return {'encoder_frozen': self.encoder_frozen}

    def train(self, mode=True):
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        # finetune.py shuffles only the training loader: sample one conformer there, use all for eval.
        return DataLoader(Conformers(frame, self.folder, targets, sample=shuffle), batch_size=batch_size,
                          shuffle=shuffle, num_workers=0,
                          collate_fn=self.encoder.collate if shuffle else self.collate_all)

    def collate_all(self, items):
        """Batch every conformer of each molecule; conformer_group maps conformers to molecules."""
        conformers = [c for cs, _ in items for c in cs]
        batch = self.encoder.collate(conformers)
        batch['conformer_group'] = torch.cat([torch.full((len(cs),), i) for i, (cs, _) in enumerate(items)])
        batch['y'] = torch.stack([y for _, y in items])
        return batch

    def param_groups(self):
        # During freeze_epochs the encoder has no gradients, so AdamW skips it (no update, no decay).
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        # Differentiable forward; do NOT use encoder.embed(). No graph is kept for a frozen encoder.
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.encoder_frozen):
            x = self.encoder(batch)
        out = self.readout(x)
        if 'conformer_group' in batch:
            # Average each molecule's conformer outputs (normalized values / logits) into one prediction.
            group = batch['conformer_group'].to(out.device)
            n = int(group.max()) + 1
            total = out.new_zeros(n, out.shape[1]).index_add_(0, group, out)
            out = total / torch.bincount(group, minlength=n).unsqueeze(1).to(out.dtype)
        return out
