import math

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from mamba import Mamba, MambaConfig


def norm(channels):
    return nn.GroupNorm(math.gcd(channels, 8), channels)


def encoder(widths):
    layers = []
    source = 1
    for target in widths:
        layers.extend(
            [
                nn.MaxPool3d(2),
                norm(source),
                nn.Conv3d(source, target, 3, padding=1),
                nn.ReLU(),
            ]
        )
        source = target
    return nn.Sequential(*layers)


class Generator(nn.Module):
    def __init__(self, img_sz, f_maps, dim, heads, patch, residual=False):
        super().__init__()
        if len(f_maps) != 3 or len(img_sz) != 3 or any(s % 8 or s < 8 for s in img_sz):
            raise ValueError(
                "Expected three stages and three dimensions divisible by eight"
            )
        self.size = tuple(img_sz)
        h, w, d = (s // 8 for s in img_sz)
        rows = max(i for i in range(1, math.isqrt(d) + 1) if d % i == 0)
        self.grid = (rows, d // rows)
        self.patch = patch
        height, width = h * rows, w * (d // rows)
        if height % patch or width % patch:
            raise ValueError("Patch size must divide the tiled feature grid")
        self.columns = width // patch
        self.tokens = height * width // patch**2
        self.encoder = encoder(f_maps)
        channels = f_maps[-1]
        self.embed = nn.Linear(channels * patch**2, dim)
        self.position = nn.Parameter(torch.empty(1, self.tokens, dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.residual = residual
        if residual:
            self.middle = nn.Sequential(
                norm(channels),
                nn.ReLU(),
                nn.Conv3d(channels, channels, 3, padding=1),
                norm(channels),
                nn.ReLU(),
                nn.Conv3d(channels, channels, 3, padding=1),
            )
        else:
            self.middle = nn.Sequential(
                *[
                    nn.TransformerEncoderLayer(
                        dim,
                        heads,
                        4 * dim,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(4)
                ]
            )
        self.restore = nn.Linear(dim, channels * patch**2)
        layers = []
        for target in reversed(f_maps):
            layers.extend(
                [
                    norm(channels),
                    nn.ConvTranspose3d(channels, target, 2, stride=2),
                    nn.ReLU(),
                ]
            )
            channels = target
        self.decoder = nn.Sequential(*layers, nn.Conv3d(channels, 1, 1), nn.Sigmoid())

    def patchify(self, volume):
        r, c = self.grid
        tiled = rearrange(volume, "b k h w (r c) -> b k (r h) (c w)", r=r, c=c)
        return rearrange(
            tiled, "b k (h p) (w q) -> b (h w) (p q k)", p=self.patch, q=self.patch
        )

    def unpatchify(self, patches):
        r, c = self.grid
        tiled = rearrange(
            patches,
            "b (h w) (p q k) -> b k (h p) (w q)",
            w=self.columns,
            p=self.patch,
            q=self.patch,
        )
        return rearrange(tiled, "b k (r h) (c w) -> b k h w (r c)", r=r, c=c)

    def forward(self, mri, output_vit_mid=False):
        if tuple(mri.shape[2:]) != self.size:
            raise ValueError("MRI dimensions differ from checkpoint settings")
        latent = self.encoder(mri)
        before = self.embed(self.patchify(latent)) + self.position
        if self.residual:
            latent = latent + self.middle(latent)
            after = self.embed(self.patchify(latent)) + self.position
        else:
            after = self.middle(before)
        latent = self.unpatchify(self.restore(after))
        pet = self.decoder(latent)
        return (before, after, pet) if output_vit_mid else pet


class Discriminator(nn.Sequential):
    def __init__(self, widths):
        super().__init__(encoder(widths), nn.Conv3d(widths[-1], 1, 1))


class VGG19Loss(nn.Module):
    def __init__(self, layer=18, chunk=8):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19

        self.phi = (
            vgg19(weights=VGG19_Weights.DEFAULT)
            .features[:layer]
            .eval()
            .requires_grad_(False)
        )
        self.chunk = chunk
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    def distance(self, predicted, target):
        a = self.phi((predicted.float() - self.mean) / self.std)
        with torch.no_grad():
            b = self.phi((target.float() - self.mean) / self.std)
        return (a - b).square().sum()

    def forward(self, predicted, target):
        def slices(t):
            return rearrange(t, "b k h w d -> (b d) k h w").split(self.chunk)

        with torch.autocast(device_type=predicted.device.type, enabled=False):
            return sum(
                checkpoint(self.distance, x, y, use_reentrant=False)
                for x, y in zip(slices(predicted), slices(target))
            ) / predicted.size(0)


def generator_loss(
    predicted, target, fake_logits, perceptual, adv_weight=1.0, perceptual_weight=1.0
):
    rec = F.mse_loss(predicted.float(), target.float())
    adv = F.logsigmoid(-fake_logits.float()).mean()
    return rec + adv_weight * adv + perceptual_weight * perceptual(predicted, target)


def discriminator_loss(real, fake):
    return F.softplus(-real.float()).mean() + F.softplus(fake.float()).mean()


class ClinicalTokens(nn.Module):
    def __init__(self, sizes, count, dim):
        super().__init__()
        offsets = torch.tensor([0, *sizes], dtype=torch.long).cumsum(0)[:-1]
        self.register_buffer("offsets", offsets)
        self.lookup = nn.Embedding(sum(sizes), dim)
        self.bias = nn.Parameter(torch.zeros(len(sizes), dim))
        self.weight = nn.Parameter(torch.randn(count, dim) * 0.02)
        self.intercept = nn.Parameter(torch.zeros(count, dim))

    def forward(self, categorical, numerical):
        cat = self.lookup(categorical + self.offsets) + self.bias
        num = numerical.unsqueeze(-1) * self.weight + self.intercept
        return torch.cat([cat, num], dim=1)


class VoxelAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(1, dim, bias=False)
        self.value = nn.Linear(1, dim, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
            nn.LayerNorm(dim),
        )

    def attend(self, y, volume):
        x = volume.flatten(2)
        q = self.query(y)
        slope = (q @ self.key.weight) / math.sqrt(q.size(-1))
        weights = (slope.float() * x.float()).softmax(dim=-1)
        return self.value((weights * x).sum(-1, keepdim=True))

    def forward(self, y, volume):
        u = y + self.attend(y, volume)
        return y + self.ffn(u)


VARIANTS = (
    "full",
    "no_gfe",
    "no_intermediate",
    "no_attention",
    "no_vit",
    "no_image",
    "no_table",
)


class Classifier(nn.Module):
    def __init__(self, generator, sizes, count, dim, f_maps, variant="full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.generator = None
        if variant not in ("no_image", "no_gfe"):
            if generator is None or generator.residual != (variant == "no_vit"):
                raise ValueError("Incompatible generator for this variant")
            self.generator = generator.eval().requires_grad_(False)
        if variant in ("no_gfe", "no_intermediate"):
            self.image_encoder = nn.Sequential(
                encoder(f_maps), nn.Conv3d(f_maps[-1], dim, 1)
            )
        if variant != "no_table":
            self.table = ClinicalTokens(sizes, count, dim)
        self.backbone = Mamba(MambaConfig(d_model=dim, n_layers=6))
        self.attention = nn.ModuleList()
        if variant not in ("no_attention", "no_image"):
            self.attention.append(VoxelAttention(dim))
            if variant != "no_gfe":
                self.attention.append(VoxelAttention(dim))
        self.head = nn.Linear(dim, 2)

    def train(self, mode=True):
        super().train(mode)
        if self.generator is not None:
            self.generator.eval()
        return self

    def forward(self, mri, cat, num):
        tokens, volumes = [], [mri]
        if self.generator is not None:
            before, after, pet = self.generator(mri, output_vit_mid=True)
            volumes.append(pet)
            if self.variant != "no_intermediate":
                tokens.extend([before, after])
        if self.variant in ("no_intermediate", "no_gfe"):
            features = self.image_encoder(volumes[-1])
            tokens.append(
                F.adaptive_avg_pool3d(features, (4, 4, 4)).flatten(2).transpose(1, 2)
            )
        if self.variant != "no_table":
            tokens.append(self.table(cat, num))
        y = self.backbone(torch.cat(tokens, dim=1)).mean(1, keepdim=True)
        for layer, volume in zip(self.attention, volumes):
            y = layer(y, volume)
        return self.head(y.squeeze(1))
