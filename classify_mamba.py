import argparse
import hashlib
from pathlib import Path

import nibabel as nib
import pandas as pd
import torch
from torch.nn.functional import cross_entropy

from data import (
    WINDOWS,
    ClinicalData,
    Volumes,
    manifest_digest,
    partitions,
    progression,
)
from evaluation import report
from models import VARIANTS, Classifier, Generator
from runtime import (
    configure,
    device,
    grad_scaler,
    loader,
    parallel,
    participant_keys,
    state,
    step,
)


def pretrained(cfg, variant, frame):
    if variant in ("no_gfe", "no_image"):
        return None, None
    residual = variant == "no_vit"
    path = (
        Path(cfg["pretrain"]["output"])
        / ("residual" if residual else "vit")
        / "generator.pt"
    )
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights["options"] != dict(cfg["model"], residual=residual):
        raise ValueError("Incompatible generator configuration")
    if set(weights["participants"]).intersection(participant_keys(frame)):
        raise ValueError("Pretraining and classification cohorts overlap")
    generator = Generator(**weights["options"])
    generator.load_state_dict(weights["model"])
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1048576), b""):
            digest.update(chunk)
    return generator, digest.hexdigest()


def fit(model, batches, cfg):
    model.train()
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["lr"],
        betas=(0.9, 0.999),
    )
    amp = cfg["fp16"] and device().type == "cuda"
    scaler = grad_scaler(amp)
    for epoch in range(1, cfg["classification"]["epochs"] + 1):
        total = 0
        for mri, cat, num, label, _ in batches:
            with torch.autocast(device().type, enabled=amp):
                logits = model(mri.to(device()), cat.to(device()), num.to(device()))
                loss = cross_entropy(logits, label.to(device()))
            step(loss, opt, scaler)
            total += loss.item() * len(label)
        print(epoch, total / len(batches.dataset), flush=True)


@torch.no_grad()
def predict(model, batches, fold):
    model.eval()
    rows = []
    for mri, cat, num, label, record in batches:
        logits = model(mri.to(device()), cat.to(device()), num.to(device()))
        probs = logits.float().softmax(dim=-1)[:, 1].cpu()
        rows.extend(
            (fold, i, y, p)
            for i, y, p in zip(record.tolist(), label.tolist(), probs.tolist())
        )
    return pd.DataFrame(rows, columns=["fold", "record_id", "label", "score"])


def export_cam(model, dataset, out, target):
    model = getattr(model, "module", model).eval()
    layer = (
        model.generator.encoder
        if model.generator is not None
        else model.image_encoder[0]
    )
    out.mkdir(parents=True, exist_ok=True)
    features = []

    def capture(module, args, output):
        features.append(output.requires_grad_(True))

    hook = layer.register_forward_hook(capture)
    try:
        for index, row in enumerate(dataset.rows):
            features.clear()
            mri, cat, num, _, record = dataset[index]
            score = model(*(t.unsqueeze(0).to(device()) for t in (mri, cat, num)))[
                0, target
            ]
            gradient = torch.autograd.grad(score, features[0])[0]
            weights = gradient.mean(dim=(2, 3, 4), keepdim=True)
            cam = (weights * features[0].detach()).sum(1, keepdim=True).relu()
            image = nib.load(row["MRI"])
            cam = torch.nn.functional.interpolate(
                cam, size=image.shape[:3], mode="trilinear", align_corners=False
            )
            cam = cam / cam.max().clamp_min(1e-12)
            nib.save(
                nib.Nifti1Image(cam[0, 0].cpu().numpy(), image.affine),
                out / f"{record}.nii.gz",
            )
    finally:
        hook.remove()


def run(cfg, variant="full", evaluate=False, gradcam=None):
    if gradcam is not None and variant == "no_image":
        raise ValueError("Grad-CAM requires imaging data")
    params = cfg["model"]
    conf = cfg["classification"]
    window, mode = conf["window"], conf["mode"]
    categorical, numerical = conf["categorical"], conf["numerical"]
    manifest_hash = manifest_digest(conf["manifest"])
    frame = progression(conf["manifest"], window, categorical, numerical)
    splits = partitions(frame, mode, cfg["seed"])
    generator, digest = pretrained(cfg, variant, frame)
    out = Path(conf["output"]) / window / mode / variant
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    for fold, (train, val) in enumerate(splits, 1):
        print(window, mode, variant, fold, flush=True)
        clinical = ClinicalData(train, categorical, numerical)
        model = Classifier(
            generator,
            clinical.sizes,
            len(clinical.columns),
            params["dim"],
            params["f_maps"],
            variant,
        )
        path = out / f"fold_{fold}.pt"
        metadata = {
            "options": params,
            "variant": variant,
            "generator": digest,
            "window": window,
            "mode": mode,
            "fold": fold,
            "train": participant_keys(train),
            "validation": participant_keys(val),
            "categorical": categorical,
            "levels": clinical.levels,
            "columns": clinical.columns,
            "mean": clinical.mean.tolist(),
            "scale": clinical.scale.tolist(),
        }
        if evaluate:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if "manifest_sha256" in saved and saved["manifest_sha256"] != manifest_hash:
                raise ValueError(
                    "Classification manifest differs from the training checkpoint"
                )
            if saved["metadata"] != metadata:
                raise ValueError("Checkpoint, split or preprocessing mismatch")
            weights = saved["model"]
            if any(k.startswith("generator.") for k in weights):
                raise ValueError("Unexpected generator weights")
            model.load_state_dict(
                {
                    **{
                        k: v
                        for k, v in model.state_dict().items()
                        if k.startswith("generator.")
                    },
                    **weights,
                }
            )
            del saved, weights
        model = parallel(model)
        dataset_opts = {
            "size": params["img_sz"],
            "clinical": clinical,
            "tabular_only": variant == "no_image",
        }
        if not evaluate:
            batches = loader(
                Volumes(train, **dataset_opts), conf["batch"], cfg["workers"], True
            )
            fit(model, batches, cfg)
            torch.save(
                {
                    "metadata": metadata,
                    "manifest_sha256": manifest_hash,
                    "model": {
                        k: v
                        for k, v in state(model).items()
                        if not k.startswith("generator.")
                    },
                },
                path,
            )
        batches = loader(
            Volumes(val, evaluation=True, **dataset_opts),
            conf["eval_batch"],
            cfg["workers"],
            False,
        )
        predictions.append(predict(model, batches, fold))
        if gradcam is not None:
            export_cam(model, batches.dataset, out / f"gradcam_{gradcam}", gradcam)
        del model, batches
    rows = pd.concat(predictions, ignore_index=True)
    rows["PTID"] = rows.record_id.map(frame.set_index("record_id").PTID)
    expected = frame if mode == "cv" else splits[0][1]
    if set(rows.record_id) != set(expected.record_id):
        raise ValueError("Incomplete evaluation")
    result = report(rows, out, conf["threshold"])
    print(result["mean"])
    return result


def main(evaluate=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", default="config.yaml")
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--window", choices=WINDOWS)
    parser.add_argument("--mode", choices=["cv", "holdout"])
    if evaluate:
        parser.add_argument("--gradcam", type=int, choices=(0, 1))
    args = parser.parse_args()
    cfg = configure(args.config_path)
    for key in ("window", "mode"):
        if getattr(args, key):
            cfg["classification"][key] = getattr(args, key)
    run(cfg, args.variant, evaluate, getattr(args, "gradcam", None))


if __name__ == "__main__":
    main()
