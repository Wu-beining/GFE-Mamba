import argparse

import nibabel as nib
import numpy as np

from data import WINDOWS, holdout, manifest, partitions, progression, separate
from runtime import configure


def header(path):
    volume = nib.load(path)
    if len(volume.shape) != 3 or not np.isfinite(volume.affine).all():
        raise ValueError(f"Expected a 3D volume with a finite affine: {path}")
    return volume.shape, volume.affine


def check(cfg):
    pairs = manifest(cfg["pretrain"]["manifest"], paired=True)
    train, valid = holdout(pairs, "val")
    conf = cfg["classification"]
    frame = progression(
        conf["manifest"], conf["window"], conf["categorical"], conf["numerical"]
    )
    separate(pairs, frame)
    if set(pairs.PET).intersection(frame.MRI):
        raise ValueError("Classification MRI overlaps with pretraining PET")
    splits = partitions(frame, conf["mode"], cfg["seed"])
    for row in pairs.itertuples():
        shape, affine = header(row.MRI)
        pet_shape, pet_affine = header(row.PET)
        if shape != pet_shape or not np.allclose(affine, pet_affine, rtol=0, atol=1e-4):
            raise ValueError(f"MRI and PET grids differ in pair {row.record_id}")
    for path in frame.MRI.unique():
        header(path)
    print(f"Pretraining pairs: {len(train)} train, {len(valid)} validation")
    print(
        f"{conf['window']}: {frame.PTID.nunique()} participants, {len(frame)} records"
    )
    for i, (fit, test) in enumerate(splits, 1):
        positive = int(test.LABEL.sum())
        print(
            f"Fold {i}: {len(fit)} train, {len(test) - positive} sMCI and {positive} pMCI evaluation records"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", default="config.yaml")
    parser.add_argument("--window", choices=WINDOWS)
    parser.add_argument("--mode", choices=("cv", "holdout"))
    args = parser.parse_args()
    config = configure(args.config_path)
    for key in ("window", "mode"):
        if getattr(args, key):
            config["classification"][key] = getattr(args, key)
    check(config)
