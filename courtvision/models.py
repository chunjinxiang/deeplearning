"""Small student-written trajectory classifiers. Output order: MADE, MISS."""
import torch
from torch import nn


class TrajectoryMLP(nn.Module):
    def __init__(self, sequence_length=32, channels=5, dropout=.2):
        super().__init__()
        if sequence_length < 4 or channels != 5 or not 0 <= dropout < 1:
            raise ValueError("Use five channels, T >= 4, dropout in [0,1).")
        self.sequence_length = sequence_length
        self.network = nn.Sequential(
            nn.Flatten(), nn.Linear(channels*sequence_length,128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128,64), nn.ReLU(), nn.Linear(64,2))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (5,self.sequence_length):
            raise ValueError(f"Expected [B,5,{self.sequence_length}].")
        return self.network(x)


class TrajectoryCNN(nn.Module):
    def __init__(self, sequence_length=32, channels=5, dropout=.2):
        super().__init__()
        if sequence_length < 4 or channels != 5 or not 0 <= dropout < 1:
            raise ValueError("Use five channels, T >= 4, dropout in [0,1).")
        self.sequence_length = sequence_length
        self.network = nn.Sequential(
            nn.Conv1d(channels,32,kernel_size=5,padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32,64,kernel_size=3,padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(64,2))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (5,self.sequence_length):
            raise ValueError(f"Expected [B,5,{self.sequence_length}].")
        return self.network(x)


def make_model(kind, sequence_length=32, dropout=.2):
    classes = {"mlp":TrajectoryMLP,"cnn1d":TrajectoryCNN}
    if kind not in classes:
        raise ValueError("Choose mlp or cnn1d.")
    return classes[kind](sequence_length=sequence_length,dropout=dropout)
