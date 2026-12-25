import argparse
from pathlib import Path

import pandas as pd
import torch

from data import Volumes, holdout, manifest, manifest_digest
from evaluation import image_metrics
from models import (
    Discriminator,
    Generator,
    VGG19Loss,
    discriminator_loss,
    generator_loss,
)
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


@torch.no_grad()
def validate(generator, batches):
    generator.eval()
    rows = []
    for mri, pet in batches:
        generated = generator(mri.to(device())).float().cpu()
        for true, pred in zip(pet, generated):
            rows.append(image_metrics(true[0].numpy(), pred[0].numpy()))
    return pd.DataFrame(rows)


def train(cfg, residual=False):
    options = dict(cfg["model"], residual=residual)
    conf = cfg["pretrain"]
    out = Path(conf["output"]) / ("residual" if residual else "vit")
    out.mkdir(exist_ok=True, parents=True)
    digest = manifest_digest(conf["manifest"])
    df = manifest(conf["manifest"], paired=True)
    training, valid = holdout(df, "val")
    size = options["img_sz"]
    train_loader = loader(Volumes(training, size), conf["batch"], cfg["workers"], True)
    val_loader = loader(Volumes(valid, size), conf["batch"], cfg["workers"], False)
    generator = parallel(Generator(**options))
    disc = parallel(Discriminator(options["f_maps"]))
    vgg = VGG19Loss(conf["vgg_layer"], conf["slice_batch"]).to(device())
    opt_g = torch.optim.Adam(generator.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
    amp = cfg["fp16"] and device().type == "cuda"
    gs, ds = (grad_scaler(amp) for _ in range(2))
    best = -float("inf")
    for epoch in range(1, conf["epochs"] + 1):
        generator.train()
        disc.train()
        for mri, pet in train_loader:
            mri, pet = mri.to(device()), pet.to(device())
            disc.requires_grad_(False)
            with torch.autocast(device().type, enabled=amp):
                fake = generator(mri)
                loss = generator_loss(
                    fake, pet, disc(fake), vgg, conf["adversarial"], conf["perceptual"]
                )
            step(loss, opt_g, gs)
            disc.requires_grad_(True)
            with torch.autocast(device().type, enabled=amp):
                loss_d = discriminator_loss(disc(pet), disc(fake.detach()))
            step(loss_d, opt_d, ds)
        metrics = validate(generator, val_loader)
        print(epoch, metrics.mean().to_dict(), flush=True)
        if metrics.ssim.mean() > best:
            best = metrics.ssim.mean()
            metrics.to_csv(out / "validation.csv", index=False)
            torch.save(
                {
                    "model": state(generator),
                    "options": options,
                    "manifest_sha256": digest,
                    "participants": participant_keys(df),
                    "validation": participant_keys(valid),
                    "epoch": epoch,
                },
                out / "generator.pt",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", default="config.yaml")
    parser.add_argument("--residual", action="store_true")
    args = parser.parse_args()
    train(configure(args.config_path), args.residual)
