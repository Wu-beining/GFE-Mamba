# GFE-Mamba

MRI-to-PET pretraining and MCI progression classification with PyTorch. Adapted from [Tinysqua/GFE-Mamba](https://github.com/Tinysqua/GFE-Mamba) under the [MIT license](LICENSE).

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

## Inputs

Set paths and baseline clinical columns in `config.yaml`. Use registered, harmonized 3D NIfTI volumes. Scan paths are relative to the CSV. Use consistent participant identifiers across disjoint pretraining and classification cohorts.

- `data/pairs.csv` requires `PTID,MRI,PET,split` with `train` and `val`. Optional `MRI_DATE,PET_DATE` enable the 10-day pairing check.
- `data/progression.csv` requires `PTID,MRI,date_diff,LABEL` and configured predictors for each MCI index visit and selected follow-up. Use days and follow-up labels 1 for AD or 0 for MCI. Alternatively supply `EXAMDATE,FOLLOWUP_DATE,FOLLOWUP_DX`. For holdout evaluation, include `split` with `train` and `test`.

## Run

```bash
python main_gan_vit.py
python evaluate_pet.py
python classify_mamba.py --window 1year --mode cv
python test_mamba.py --window 1year --mode cv
python classify_mamba.py --window 3year --mode cv
python test_mamba.py --window 3year --mode cv
```

Use `--mode holdout` for the fixed split. Seven-fold CV uses all eligible records grouped by participant. Each fold uses training-only clinical statistics and the training mean interval at evaluation. Results in `runs/` include predictions, fold metrics, ROC curves and unweighted metric means on the original scale.

Set `--variant` to `full`, `no_gfe`, `no_intermediate`, `no_attention`, `no_vit`, `no_image` or `no_table` for training and evaluation. Run `python main_gan_vit.py --residual` before `no_vit`. Add `--gradcam 1` to image-based evaluation to export AD activation maps.
