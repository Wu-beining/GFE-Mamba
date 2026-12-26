import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch import nn

from check_data import check
from classify_mamba import run
from data import ClinicalData, holdout, manifest, progression
from evaluate_pet import pairwise
from evaluation import scores
from main_gan_vit import train
from models import VARIANTS, Classifier, Generator, VoxelAttention
from runtime import configure

SMALL = {
    "img_sz": [16, 16, 24],
    "f_maps": [4, 8, 16],
    "dim": 16,
    "heads": 2,
    "patch": 2,
}


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_attention(self):
        module = VoxelAttention(16)
        y = torch.randn(2, 1, 16)
        volume = torch.rand(2, 1, 5, 4, 3)
        x = volume.flatten(2).transpose(1, 2)
        weights = (module.query(y) @ module.key(x).transpose(-1, -2) / 4).softmax(-1)
        torch.testing.assert_close(module.attend(y, volume), weights @ module.value(x))

    def test_models(self):
        x = torch.rand(2, 1, *SMALL["img_sz"])
        for name in VARIANTS:
            with self.subTest(variant=name):
                g = Generator(**SMALL, residual=name == "no_vit")
                latent = g.encoder(x)
                torch.testing.assert_close(g.unpatchify(g.patchify(latent)), latent)
                model = Classifier(g, [3, 4], 3, 16, SMALL["f_maps"], name).train()
                logits = model(x, torch.ones(2, 2, dtype=torch.long), torch.randn(2, 3))
                self.assertEqual(tuple(logits.shape), (2, 2))
                logits.sum().backward()
                self.assertTrue(all(p.grad is None for p in g.parameters()))
                self.assertTrue(
                    all(
                        p.grad is not None and torch.isfinite(p.grad).all()
                        for p in model.parameters()
                        if p.requires_grad
                    )
                )

    def test_preprocessing(self):
        df = pd.DataFrame(
            {
                "PTID": ["a", "b", "a"],
                "MRI": ["x", "y", "z"],
                "split": ["train", "train", "test"],
                "sex": ["f", "f", "m"],
                "age": [5, 5, 6],
                "date_diff": [150, 350, 180],
            }
        )
        with self.assertRaises(ValueError):
            holdout(df, "test")
        clinical = ClinicalData(df.iloc[:2], ["sex"], ["age"])
        cat, num = clinical.transform(df.iloc[2:], True)
        self.assertEqual(cat.tolist(), [[0]])
        self.assertEqual(num.tolist(), [[1.0, 0.0]])

    def test_windows(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "records.csv"
            pd.DataFrame(
                {
                    "PTID": "a",
                    "MRI": ["a.nii", "b.nii", "c.nii", "d.nii"] * 2,
                    "FOLLOWUP_DX": "AD",
                    "date_diff": [149, 150, 365, 366, 729, 730, 1095, 1096],
                }
            ).to_csv(path, index=False)
            for w, days in [("1year", [150, 365]), ("3year", [730, 1095])]:
                self.assertEqual(progression(path, w, [], []).date_diff.tolist(), days)

    def test_last_followup_per_mri_and_window(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "records.csv"
            path.write_text(
                "PTID,MRI,date_diff,LABEL,AGE,Years_bl\n"
                "a,m,1050,1,70,2.5\n"
                "a,m,750,1,70,2.5\n"
                "a,m,900,1,70,2.5\n"
                "a,m,1100,0,70,2.5\n"
                "a,m,180,1,70,2.5\n"
                "a,m,240,0,70,2.5\n"
                "a,n,220,1,71,3.5\n"
            )
            three = progression(path, "3year", [], ["AGE"])
            self.assertEqual(three.date_diff.tolist(), [1050])
            self.assertEqual(three.AGE.tolist(), [70])
            one = progression(path, "1year", [], ["AGE"])
            self.assertEqual(one.date_diff.tolist(), [240, 220])
            self.assertEqual(one.LABEL.tolist(), [0, 1])
            self.assertEqual(one.record_id.tolist(), [5, 6])

    def test_no_fallback_to_earlier_diagnosis(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "records.csv"
            path.write_text(
                "PTID,MRI,EXAMDATE,FOLLOWUP_DATE,FOLLOWUP_DX\n"
                "a,m,20200101,20200701,AD\n"
                "a,m,20200101,20201101,CN\n"
                "b,n,20200101,20201101,AD\n"
                "b,n,20200101,20200701,MCI\n"
            )
            selected = progression(path, "1year", [], [])
            self.assertEqual(selected.PTID.tolist(), ["b"])
            self.assertEqual(selected.LABEL.tolist(), [1])

    def test_acquisition_dates(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pairs.csv"
            for value in ["20200111", "2020-01-11"]:
                path.write_text(
                    f"PTID,MRI,PET,MRI_DATE,PET_DATE\na,m,p,20200101,{value}\n"
                )
                self.assertEqual(len(manifest(path, paired=True)), 1)
            path.write_text("PTID,MRI,PET,MRI_DATE,PET_DATE\na,m,p,20200101,20200112\n")
            with self.assertRaisesRegex(ValueError, "ten days"):
                manifest(path, paired=True)
            path.write_text("PTID,MRI,PET,MRI_DATE\na,m,p,20200101\n")
            with self.assertRaisesRegex(ValueError, "PET_DATE"):
                manifest(path, paired=True)

    def test_followup_dates(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "progression.csv"
            path.write_text(
                "PTID,MRI,EXAMDATE,FOLLOWUP_DATE,FOLLOWUP_DX\na,m,20200101,20200701,AD\n"
            )
            row = progression(path, "1year", [], []).iloc[0]
            self.assertEqual((row.date_diff, row.LABEL), (182, 1))
            path.write_text("PTID,MRI,date_diff,LABEL\na,m,240,1\na,m,240,0\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                progression(path, "1year", [], [])

    def test_metrics(self):
        result = scores([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.8])
        self.assertEqual(result["precision"], 1.0)
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertEqual(result["auc"], 1.0)
        self.assertEqual(result["f1"], 0.8)

    @patch("torch.cuda.is_available", return_value=False)
    @patch("torch.cuda.device_count", return_value=0)
    @patch("torchvision.models.vgg19")
    def test_training_and_reload(self, vgg, *_):
        vgg.return_value = SimpleNamespace(
            features=nn.Sequential(nn.Conv2d(3, 2, 1), nn.ReLU())
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(temp)
            cfg = configure(Path(__file__).with_name("config.yaml"))
            cfg.update(model=SMALL, workers=0)
            first, second = cfg["pretrain"], cfg["classification"]
            first.update(manifest=root / "pairs.csv", output=temp, epochs=1)
            second.update(
                manifest=root / "records.csv",
                output=temp,
                epochs=1,
                batch=8,
                categorical=["group"],
                numerical=["age"],
            )
            rng = np.random.default_rng(5)

            def image(i):
                name = f"{i}.nii.gz"
                nib.save(
                    nib.Nifti1Image(
                        rng.random(SMALL["img_sz"], dtype=np.float32), np.eye(4)
                    ),
                    root / name,
                )
                return name

            pairs = pd.DataFrame(
                [
                    {
                        "PTID": str(i),
                        "MRI": image(i),
                        "PET": image(i + 10),
                        "split": "train" if i < 2 else "val",
                    }
                    for i in range(4)
                ]
            )
            pairs.to_csv(first["manifest"], index=False)
            train(cfg)
            self.assertEqual(pairwise(cfg)["ssim"].shape, (2, 2))
            pairs.iloc[::-1].to_csv(first["manifest"], index=False)
            with self.assertRaisesRegex(ValueError, "manifest"):
                pairwise(cfg)
            pairs.to_csv(first["manifest"], index=False)
            records = []
            for i in range(7):
                for label in range(2):
                    name = image(i * 2 + 20 + label)
                    records.append(
                        {
                            "PTID": f"p{i}",
                            "MRI": name,
                            "date_diff": 180 + label * 120,
                            "LABEL": label,
                            "group": i % 2,
                            "age": 70 + i,
                            "split": "test" if i == 0 else "train",
                        }
                    )
            frame = pd.DataFrame(records)
            frame.to_csv(second["manifest"], index=False)
            for mode, count in [("cv", 7), ("holdout", 1)]:
                second["mode"] = mode
                check(cfg)
                result = run(cfg)
                self.assertEqual(result, run(cfg, evaluate=True))
                output = root / "1year" / mode / "full"
                folds = pd.read_csv(output / "folds.csv")
                self.assertEqual(len(folds), count)
                self.assertAlmostEqual(folds.f1.mean(), result["mean"]["f1"])
                self.assertEqual(
                    len(pd.read_csv(output / "predictions.csv")), count * 2
                )
            run(cfg, evaluate=True, gradcam=1)
            self.assertEqual(
                nib.load(output / "gradcam_1" / "0.nii.gz").shape,
                tuple(SMALL["img_sz"]),
            )
            pet_path = root / pairs.PET.iloc[0]
            nib.save(
                nib.Nifti1Image(np.zeros(SMALL["img_sz"]), np.diag([2, 1, 1, 1])),
                pet_path,
            )
            with self.assertRaisesRegex(ValueError, "grids differ"):
                check(cfg)
            changed = frame.copy()
            changed.loc[changed.split == "test", "LABEL"] = [1, 0]
            changed.to_csv(second["manifest"], index=False)
            with self.assertRaisesRegex(ValueError, "manifest"):
                run(cfg, evaluate=True)
            frame.loc[frame.PTID == "p0", "PTID"] = "0"
            frame.to_csv(second["manifest"], index=False)
            with self.assertRaisesRegex(ValueError, "overlap"):
                run(cfg)


if __name__ == "__main__":
    unittest.main()
