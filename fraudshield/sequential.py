from collections import defaultdict, deque
from collections.abc import Sequence
from itertools import groupby

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from .domain import Event


def sequences(events: Sequence[Event], matrix: NDArray, length: int = 12) -> tuple[NDArray, NDArray]:
    windows = np.zeros((len(matrix), length, matrix.shape[1]), dtype=np.float32)
    valid = np.zeros((len(matrix), length), dtype=bool)
    histories: dict[str, deque[NDArray]] = defaultdict(lambda: deque(maxlen=length - 1))
    for _, group in groupby(enumerate(events), key=lambda row: row[1].occurred_at):
        same_time = list(group)
        for index, event in same_time:
            sequence = [*histories[event.account_id], matrix[index]]
            windows[index, -len(sequence):] = sequence
            valid[index, -len(sequence):] = True
        for index, event in same_time:
            histories[event.account_id].append(matrix[index])
    return windows, valid


class TransformerEncoder(nn.Module):
    def __init__(self, n_features: int, length: int) -> None:
        super().__init__()
        self.projection = nn.Linear(n_features, 32)
        self.positions = nn.Parameter(torch.zeros(1, length, 32))
        layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(32, 1)

    def forward(self, features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(self.projection(features) + self.positions, src_key_padding_mask=~valid)
        return self.head(encoded[:, -1]).squeeze(-1)


class SequentialModel:
    def __init__(self, seed: int, epochs: int) -> None:
        self.seed = seed
        self.epochs = epochs

    def fit(self, inputs: tuple[NDArray, NDArray], labels: NDArray) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(True)
        features, valid = inputs
        train_values = features[valid]
        self.center = train_values.mean(axis=0)
        self.scale = np.maximum(train_values.std(axis=0), 1e-6)
        self.model = TransformerEncoder(features.shape[2], features.shape[1])
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.0015)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(labels) - labels.sum()) / labels.sum()))
        values = self.tensors(inputs)
        targets = torch.tensor(labels, dtype=torch.float32)
        self.model.train()
        for _ in range(self.epochs):
            for indices in torch.randperm(len(labels)).split(128):
                optimizer.zero_grad()
                scores = self.model(values[0][indices], values[1][indices])
                loss = loss_fn(scores, targets[indices])
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
        self.model.eval()

    def tensors(self, inputs: tuple[NDArray, NDArray]) -> tuple[torch.Tensor, torch.Tensor]:
        features, valid = inputs
        scaled = np.clip((features - self.center) / self.scale, -12, 12)
        return torch.from_numpy(scaled), torch.from_numpy(valid)

    @torch.inference_mode()
    def raw(self, inputs: tuple[NDArray, NDArray]) -> NDArray:
        features, valid = self.tensors(inputs)
        return torch.cat([self.model(values, mask) for values, mask in zip(
            features.split(256), valid.split(256), strict=True
        )]).numpy()
