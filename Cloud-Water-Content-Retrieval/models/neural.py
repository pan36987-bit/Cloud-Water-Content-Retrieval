"""Reconstructed Table 2 MLP and profile LSTM (article Section 2.6.1).

Sequence construction is explicit. The recovered BasicLSTM instead has sequence
length one; these implementations must not be treated as the same experiment.
"""

import numpy as np
import torch
from torch import nn


class ProfileLSTM(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.lstm = nn.LSTM(dimension, 64, num_layers=2, dropout=0.2, batch_first=True)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        return self.output(self.lstm(x)[0])


class NeuralRegressor:
    def __init__(self, kind="mlp", epochs=100, seed=42):
        self.kind, self.epochs, self.seed = kind, epochs, seed

    def _network(self, dimension):
        if self.kind == "mlp":
            return nn.Sequential(
                nn.Linear(dimension, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
        return ProfileLSTM(dimension)

    def fit(self, x, y, groups):
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        self.mean_ = x.mean(axis=0)
        self.scale_ = np.maximum(x.std(axis=0), 1e-6)
        xx = torch.tensor((x - self.mean_) / self.scale_, dtype=torch.float32)
        yy = torch.tensor(y[:, None], dtype=torch.float32)
        self.network_ = self._network(x.shape[1])
        opt = torch.optim.Adam(self.network_.parameters(), lr=0.001)
        rng = np.random.default_rng(self.seed)
        self.loss_ = []
        for epoch in range(self.epochs):
            self.network_.train()
            batches = (
                [
                    np.flatnonzero(groups == g)
                    for g in rng.permutation(np.unique(groups))
                ]
                if self.kind == "lstm"
                else np.array_split(
                    rng.permutation(len(y)), max(1, int(np.ceil(len(y) / 256)))
                )
            )
            losses = []
            for ids in batches:
                xb = xx[ids]
                yb = yy[ids]
                if self.kind == "lstm":
                    xb = xb[None]
                    yb = yb[None]
                p = self.network_(xb)
                loss = ((p - yb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            self.loss_.append(float(np.mean(losses)))
        self.network_.eval()
        return self

    def predict(self, x, groups):
        xx = torch.tensor((x - self.mean_) / self.scale_, dtype=torch.float32)
        out = np.zeros(len(x))
        with torch.no_grad():
            if self.kind == "mlp":
                return self.network_(xx).numpy().ravel()
            for g in np.unique(groups):
                ids = np.flatnonzero(groups == g)
                out[ids] = self.network_(xx[ids][None]).numpy().ravel()
        return out
