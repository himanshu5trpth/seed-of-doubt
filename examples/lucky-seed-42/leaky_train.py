"""Synthetic leaky training script example for `seedcheck scan` AST diagnostics."""

import random
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

SEED = 42


def train_model(features, labels, dataset):
    # Hazard 1: unseeded data split leaks split variance into model evaluation
    x_tr, x_te, y_tr, y_te = train_test_split(features, labels, test_size=0.2)

    # Hazard 2: cuDNN autotuning selects non-deterministic kernels
    torch.backends.cudnn.benchmark = True

    # Hazard 3: DataLoader(shuffle=True) without an explicit Generator
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Hazard 4: unseeded Python random sampling without random.seed(...)
    noise = random.random()
    return len(x_tr), len(x_te), len(loader), noise
