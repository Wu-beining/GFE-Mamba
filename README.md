# GFE-Mamba

GFE-Mamba predicts progression from mild cognitive impairment (MCI) to Alzheimer's disease using a baseline MRI and clinical measurements. Paired MRI and PET scans are used for pretraining. Classification requires no acquired PET scan.

## Architecture

A 3D generator learns to synthesize PET from MRI. During classification, the frozen generator provides features from both sides of its vision transformer (ViT). Six Mamba layers combine these features with clinical tokens. After mean pooling, the classifier attends to the MRI and then the synthesized PET.

```mermaid
flowchart LR
    M[MRI] --> G[Frozen generator]
    G -->|Pre- and post-ViT tokens| B[6 Mamba layers]
    C[Clinical variables] -->|Clinical tokens| B
    B --> P[Mean pooling] --> A[MRI attention] --> D[PET attention]
    M --> A
    G -->|Synthesized PET| D
    D --> Y[sMCI or pMCI]
```

## Installation

Run the commands from the repository root. The CPU tests use small temporary volumes and a lightweight substitute for the VGG feature extractor.

```bash
git clone https://github.com/Wu-beining/GFE-Mamba.git
cd GFE-Mamba
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

Tested with Python 3.12, PyTorch 2.5.1 and torchvision 0.20.1. For full training, use a CUDA build of PyTorch matched to torchvision. The first pretraining run downloads the VGG19 weights through torchvision unless they are already cached.

## Data preparation

Set the manifest paths and clinical columns in [config.yaml](config.yaml). Scan paths are relative to the CSV containing them. Use harmonized, single-channel 3D NIfTI volumes with each MRI–PET pair registered to the same grid. Use consistent participant IDs across files and keep pretraining and classification participants disjoint. Participant data and trained checkpoints are not distributed here.

### Pretraining · `data/pairs.csv`

Use one row per pair and assign each participant to either `train` or `val`. The two date columns are optional together. When supplied, acquisition dates must be at most 10 days apart. Dates accept `YYYY-MM-DD` or `YYYYMMDD`.

```csv
PTID,MRI,PET,split,MRI_DATE,PET_DATE
A,scans/A_mri.nii.gz,scans/A_pet.nii.gz,train,2020-01-01,2020-01-04
B,scans/B_mri.nii.gz,scans/B_pet.nii.gz,val,2020-02-01,2020-02-06
```

### Classification · `data/progression.csv`

Use one row per MCI index visit and selected follow-up. Predictors come from the index visit. The following rows illustrate the file format.

```csv
PTID,MRI,date_diff,LABEL,PTGENDER,APOE4,AGE,MMSE,CDRSB,ADAS11,ADAS13,split
C,scans/C_mri.nii.gz,300,0,Female,0,72,28,1.5,9,14,train
D,scans/D_mri.nii.gz,920,1,Male,1,74,25,2,12,19,test
```

- `date_diff` is the interval in days. Alternatively provide `EXAMDATE` and `FOLLOWUP_DATE`.
- `LABEL` is 0 for stable MCI (sMCI) or 1 for progression to AD (pMCI). Alternatively provide `FOLLOWUP_DX` as `MCI` or `AD`. If present, `INDEX_DX` must be `MCI` for a row to be included.
- The `1year` window includes days 150–365 and `3year` includes days 730–1095. Rows with missing configured predictors are excluded.
- `cv` uses all eligible records, ignores `split` and groups participants into seven stratified folds. `holdout` requires a fixed `train`/`test` split. Both classes must occur in each training and evaluation partition.

Check the manifests, participant separation, fold composition and volume headers before training.

```bash
python check_data.py --window 1year --mode cv
python check_data.py --window 3year --mode cv
```

## Training and evaluation

All commands accept `--config_path` for a separate YAML configuration. Default global batch sizes are 2 for pretraining and 8 for classification.

### 1. Pretrain the generator

```bash
python main_gan_vit.py
python evaluate_pet.py
```

The checkpoint with the highest mean validation SSIM is saved to `runs/pretrain/vit/generator.pt` alongside `validation.csv`. The optional evaluation command computes all pairwise SSIM and PSNR values for the validation set.

### 2. Train and evaluate the classifier

```bash
python classify_mamba.py --window 1year --mode cv
python test_mamba.py --window 1year --mode cv
python classify_mamba.py --window 3year --mode cv
python test_mamba.py --window 3year --mode cv
```

For a fixed split, use `--mode holdout` throughout. Clinical preprocessing is fitted on each training partition. Training uses the observed follow-up interval. Evaluation substitutes the training partition's mean interval. Keep the input manifests unchanged when reloading checkpoints.

### 3. Ablations and activation maps

Use the same `--variant` for training and evaluation.

| Variant | Configuration |
| --- | --- |
| `full` | Generator features, clinical tokens and both attention stages |
| `no_gfe` | Trainable MRI encoder, clinical tokens, Mamba and MRI attention |
| `no_intermediate` | Encode synthesized PET in place of intermediate generator features |
| `no_attention` | Omit both voxel attention stages |
| `no_vit` | Use a residual generator pretrained with `python main_gan_vit.py --residual` |
| `no_image` | Clinical tokens only |
| `no_table` | Imaging features only |

```bash
python classify_mamba.py --window 1year --mode cv --variant no_gfe
python test_mamba.py --window 1year --mode cv --variant no_gfe --gradcam 1
```

For image-based variants, `--gradcam 1` exports pMCI activation maps and `--gradcam 0` exports sMCI maps.

## Outputs

Classification results are written to `runs/classification/<window>/<mode>/<variant>/`.

| File | Contents |
| --- | --- |
| `fold_*.pt` | Classifier checkpoints and preprocessing metadata |
| `predictions.csv` | Record-level labels, probabilities and predictions |
| `folds.csv` | Confusion counts, precision, recall, F1, accuracy, MCC and AUC per fold |
| `metrics.json` | Unweighted fold means, standard deviations and mean row-normalized confusion matrix in pMCI, sMCI order |
| `roc.csv` | Fold ROC curves on a common false positive rate grid |
| `gradcam_<class>/*.nii.gz` | Optional activation maps |

The default decision threshold is 0.5. AUC uses continuous scores. Metrics are computed separately for each fold and averaged before rounding.
