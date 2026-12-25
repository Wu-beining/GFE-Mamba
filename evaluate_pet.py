import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import Volumes, holdout, manifest, manifest_digest
from evaluation import image_metrics
from models import Generator
from runtime import configure, device, parallel, participant_keys


@torch.no_grad()
def pairwise(cfg, residual=False):
    conf = cfg["pretrain"]
    out = Path(conf["output"]) / ("residual" if residual else "vit")
    checkpoint = torch.load(out / "generator.pt", map_location="cpu", weights_only=True)
    if "manifest_sha256" in checkpoint and checkpoint[
        "manifest_sha256"
    ] != manifest_digest(conf["manifest"]):
        raise ValueError("MRI-PET manifest differs from the training checkpoint")
    model = Generator(**checkpoint["options"])
    model.load_state_dict(checkpoint["model"])
    model = parallel(model).eval()
    frame = manifest(conf["manifest"], paired=True)
    _, valid = holdout(frame, "val")
    if checkpoint["validation"] != participant_keys(valid):
        raise ValueError("Validation participants changed")
    data = Volumes(valid, checkpoint["options"]["img_sz"])
    size = len(data)
    matrices = {name: np.empty((size, size)) for name in ("psnr", "ssim")}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        paths = [Path(tmp) / f"{j}.npy" for j in range(size)]
        for path, row in zip(paths, data.rows):
            mri = data.image(row["MRI"]).unsqueeze(0).to(device())
            np.save(path, model(mri)[0, 0].cpu().numpy())
        for i, row in enumerate(data.rows):
            actual = data.image(row["PET"])[0].numpy()
            for j, path in enumerate(paths):
                for name, value in image_metrics(
                    actual, np.load(path, mmap_mode="r")
                ).items():
                    matrices[name][i, j] = value
    for name, matrix in matrices.items():
        pd.DataFrame(matrix, index=valid.record_id, columns=valid.record_id).to_csv(
            out / f"{name}.csv"
        )
        print(
            name,
            "mean",
            matrix.diagonal().mean(),
            "accuracy",
            np.mean(matrix.diagonal() == matrix.max(axis=1)),
        )
    return matrices


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", default="config.yaml")
    parser.add_argument("--residual", action="store_true")
    args = parser.parse_args()
    pairwise(configure(args.config_path), args.residual)
