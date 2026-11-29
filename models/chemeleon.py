"""CheMeleon (Chemprop v2 message-passing foundation model) encoder with a readout head from models/readouts.py."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from chemprop import featurizers, nn as cnn
from chemprop.data import MoleculeDatapoint, MoleculeDataset, collate_batch
from models.readouts import build_readout


class CheMeleonModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.dev = cfg, torch.device(device)
        ckpt = torch.load(Path(cfg.checkpoint).expanduser(), map_location='cpu', weights_only=True)
        self.encoder = cnn.BondMessagePassing(**ckpt['hyper_parameters'])
        self.encoder.load_state_dict(ckpt['state_dict'])
        self.agg = cnn.MeanAggregation()
        self.featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(  # CheMeleon requires the V2 atom features
            atom_featurizer=featurizers.MultiHotAtomFeaturizer.v2())
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(readout, self.encoder.output_dim, n_targets)
        self.to(self.dev)

    @property
    def device(self):
        return self.dev

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        data = MoleculeDataset([MoleculeDatapoint.from_smi(s, yi) for s, yi in zip(frame.canonical_smiles, y)],
                               self.featurizer)
        collate = lambda items: (lambda b: {'bmg': b.bmg, 'y': b.Y})(collate_batch(items))
        return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=0)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        bmg = batch['bmg']
        bmg.to(self.dev)
        return self.readout(self.agg(self.encoder(bmg), bmg.batch))
