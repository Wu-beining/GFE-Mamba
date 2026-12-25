import hashlib
import random

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader


def configure(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return config


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parallel(module):
    module = module.to(device())
    return torch.nn.DataParallel(module) if torch.cuda.device_count() > 1 else module


def state(model):
    return getattr(model, "module", model).state_dict()


def loader(dataset, batch, workers, training):
    return DataLoader(
        dataset,
        batch_size=batch,
        shuffle=training,
        num_workers=workers,
        pin_memory=device().type == "cuda",
        drop_last=False,
    )


def step(loss, optimizer, scaler):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    optimizer.zero_grad(set_to_none=True)
    scaler.update()


def participant_keys(frame):
    return sorted({hashlib.sha256(pid.encode()).hexdigest() for pid in frame.PTID})


def grad_scaler(enabled):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)
