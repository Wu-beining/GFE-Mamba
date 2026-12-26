import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.transforms import Compose, LoadImage, Resize, ScaleIntensity
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

WINDOWS = {"1year": (150, 365), "3year": (730, 1095)}
RESERVED = {
    "PTID",
    "RID",
    "LABEL",
    "DX",
    "DXCHANGE",
    "EXAMDATE",
    "MRI",
    "PET",
    "SPLIT",
    "FDG",
    "AV45",
    "PIB",
    "DATE_DIFF",
    "INDEX_DX",
    "FOLLOWUP_DX",
    "FOLLOWUP_DATE",
    "RECORD_ID",
}


def require_columns(df, fields):
    missing = sorted(set(fields) - set(df.columns))
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))


def dates(df, column):
    values = df[column].astype("string").str.strip()
    if (
        not values.str.fullmatch(r"([0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2})")
        .fillna(False)
        .all()
    ):
        raise ValueError(f"Expected YYYY-MM-DD or YYYYMMDD in {column}")
    return pd.to_datetime(values.str.replace("-", "", regex=False), format="%Y%m%d")


def manifest_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(path, paired=False):
    path = Path(path)
    date_cols = ["MRI_DATE", "PET_DATE", "EXAMDATE", "FOLLOWUP_DATE"]
    df = pd.read_csv(
        path, dtype=dict.fromkeys(["PTID", *date_cols], str), skipinitialspace=True
    )
    cols = ["MRI", "PET"] if paired else ["MRI"]
    keys = ["PTID", *cols]
    require_columns(df, keys)
    if df.empty or df[keys].isna().any().any():
        raise ValueError("Empty dataset or missing scan identifiers")
    df["PTID"] = df.PTID.str.strip()
    if df.PTID.eq("").any():
        raise ValueError("Empty participant ID")
    for col in cols:
        df[col] = df[col].map(lambda name: str((path.parent / str(name)).resolve()))
        if df.groupby(col).PTID.nunique().max() > 1:
            raise ValueError("A scan maps to multiple participants")
    if paired:
        if set(df.MRI).intersection(df.PET):
            raise ValueError("MRI and PET paths must be distinct")
        if "MRI_DATE" in df or "PET_DATE" in df:
            require_columns(df, ["MRI_DATE", "PET_DATE"])
            days = (dates(df, "MRI_DATE") - dates(df, "PET_DATE")).abs().dt.days
            if (days > 10).any():
                raise ValueError("MRI and PET must be acquired within ten days")
        if df.duplicated(cols).any():
            raise ValueError("Duplicate pair")
    df["record_id"] = np.arange(len(df))
    return df


def progression(path, window, categorical, numerical):
    fields = categorical + numerical
    if len(set(fields)) != len(fields) or any(k.upper() in RESERVED for k in fields):
        raise ValueError("Invalid predictor list")
    df = manifest(path)
    require_columns(df, fields)
    if "FOLLOWUP_DX" not in df:
        require_columns(df, ["LABEL"])
    if "FOLLOWUP_DATE" not in df:
        require_columns(df, ["date_diff"])
    if "INDEX_DX" in df:
        df = df[df.INDEX_DX == "MCI"].copy()
    if "FOLLOWUP_DATE" in df:
        require_columns(df, ["EXAMDATE"])
        days = (dates(df, "FOLLOWUP_DATE") - dates(df, "EXAMDATE")).dt.days
        if "date_diff" in df and not (df.date_diff == days).all():
            raise ValueError("Inconsistent interval")
        df["date_diff"] = days
    df["date_diff"] = pd.to_numeric(df.date_diff, errors="raise")
    df = df[df.date_diff.between(*WINDOWS[window])].copy()

    # Select the last visit before checking eligibility so we never fall back
    # to an earlier diagnosis when the last visit is excluded.
    index_mri = ["PTID", "MRI"]
    latest = df.groupby(index_mri)["date_diff"].transform("max")
    df = df[df.date_diff == latest].copy()
    if df.duplicated(index_mri).any():
        raise ValueError("Duplicate prediction record at the last follow-up")
    if "FOLLOWUP_DX" in df:
        df = df[df.FOLLOWUP_DX.isin(["MCI", "AD"])].copy()
        labels = df.FOLLOWUP_DX.eq("AD").astype(int)
        if "LABEL" in df and not (df.LABEL == labels).all():
            raise ValueError("Follow-up diagnosis and label disagree")
        df["LABEL"] = labels
    for field in numerical:
        df[field] = pd.to_numeric(df[field], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=fields + ["LABEL"])
    if df.empty or not df.LABEL.isin([0, 1]).all():
        raise ValueError("Expected binary LABEL values in the selected window")
    return df.reset_index(drop=True)


def separate(train, val):
    if train.empty or val.empty or set(train.PTID) & set(val.PTID):
        raise ValueError("Partitions are empty or share participants")
    if set(train.MRI) & set(val.MRI):
        raise ValueError("Partitions share MRI scans")


def holdout(df, evaluation):
    require_columns(df, ["split"])
    if not df.split.isin(["train", evaluation]).all():
        raise ValueError(f"Expected train and {evaluation} rows")
    train, val = df[df.split == "train"], df[df.split == evaluation]
    separate(train, val)
    return train, val


def partitions(df, mode, seed):
    if mode == "holdout":
        pairs = [holdout(df, "test")]
    elif mode == "cv":
        if df.PTID.nunique() < 7:
            raise ValueError("Seven folds require at least seven participants")
        splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
        pairs = [
            (df.iloc[a], df.iloc[b]) for a, b in splitter.split(df, df.LABEL, df.PTID)
        ]
    else:
        raise ValueError(mode)
    for train, val in pairs:
        separate(train, val)
        if min(train.LABEL.nunique(), val.LABEL.nunique()) < 2:
            raise ValueError("Both classes must occur in each partition")
    return pairs


class ClinicalData:
    def __init__(self, train, categorical, numerical):
        self.levels = {
            c: sorted(train[c].astype(str).unique().tolist()) for c in categorical
        }
        self.sizes = [len(v) + 1 for v in self.levels.values()]
        self.columns = numerical + ["date_diff"]
        stats = train[self.columns].astype(float)
        self.mean = stats.mean().to_numpy()
        self.scale = stats.std(ddof=0).replace(0, 1).to_numpy()

    def transform(self, frame, evaluation):
        cat = np.empty((len(frame), len(self.levels)), dtype=np.int64)
        for i, (name, levels) in enumerate(self.levels.items()):
            cat[:, i] = (
                pd.Categorical(frame[name].astype(str), categories=levels).codes + 1
            )
        num = frame[self.columns].to_numpy(dtype=float, copy=True)
        if evaluation:
            num[:, -1] = self.mean[-1]
        return torch.from_numpy(cat), torch.tensor(
            (num - self.mean) / self.scale, dtype=torch.float32
        )


class Volumes(Dataset):
    def __init__(self, df, size, clinical=None, evaluation=False, tabular_only=False):
        self.rows = df.to_dict("records")
        self.paired = clinical is None
        self.tabular_only = tabular_only
        if not self.paired:
            self.cat, self.num = clinical.transform(df, evaluation)
        self.load = Compose(
            [
                LoadImage(image_only=True, ensure_channel_first=True),
                Resize(size, mode="trilinear", align_corners=False),
                ScaleIntensity(),
            ]
        )

    def __len__(self):
        return len(self.rows)

    def image(self, path):
        t = self.load(path).as_tensor().float()
        if t.shape[0] != 1 or not torch.isfinite(t).all():
            raise ValueError("Expected a finite single-channel volume")
        return t

    def __getitem__(self, i):
        row = self.rows[i]
        mri = torch.empty(0) if self.tabular_only else self.image(row["MRI"])
        if self.paired:
            return mri, self.image(row["PET"])
        return mri, self.cat[i], self.num[i], int(row["LABEL"]), row["record_id"]
