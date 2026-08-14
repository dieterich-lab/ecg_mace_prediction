#!/usr/bin/env python3
"""End-to-end ECG-Transformer + Tabular fusion training for 365-day MACE prediction.

Architecture
------------
ECG backbone  : pretrained ECGTransformerModel (from a fine-tuned checkpoint)
Tabular branch: BatchNorm1d → Linear(tab_dim, 128) → GELU → Dropout
Fusion head   : Linear(768+128, 256) → GELU → Dropout → Linear(256, 1)

The backbone is trained with a lower LR than the newly added head (differential LR).
The backbone may optionally be frozen for the first N gradient steps.

Tabular features (25-dim)
--------------------------
  age, sex_binary                                       (2)
  creatinine, hemoglobin, wbc, potassium, glucose,
    sodium, ntprobnp, troponin_t                        (8)
  {lab}_missing binary indicators                       (8)
  heart_failure, ckd, diabetes, hypertension,
    prior_mi, afib, stroke                              (7)

Usage
-----
python mimic_iv/src/train_ecg_tabular_fusion.py \
    --config configs/mace_365_allcause_tabular_fusion.yaml

Override any config key at the command line with --key value:
  --backbone_lr 5e-6 --head_lr 5e-4 --dropout 0.3
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

# ── fairseq-signals bootstrap ───────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
FS_PATH = ROOT / "fairseq-signals"
if str(FS_PATH) not in sys.path:
    sys.path.insert(0, str(FS_PATH))

from fairseq_signals.models.classification.ecg_transformer_classifier import (  # noqa: E402
    ECGTransformerClassificationModel,
)

# ── Feature column lists ─────────────────────────────────────────────────────
LAB_COLS = [
    "creatinine", "hemoglobin", "wbc", "potassium", "glucose",
    "sodium", "ntprobnp", "troponin_t",
]
ICD_COLS = [
    "heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib", "stroke",
]
TAB_COLS = (
    ["age", "sex_binary"]
    + LAB_COLS
    + [f"{c}_missing" for c in LAB_COLS]
    + ICD_COLS
)
TAB_DIM = len(TAB_COLS)  # 25


# ── SquashFS helpers ─────────────────────────────────────────────────────────

@contextmanager
def mount_sqsh(sqsh: Path):
    """Mount a squashfs archive and yield the mount-point Path."""
    if not shutil.which("squashfuse"):
        raise RuntimeError("squashfuse not found on PATH.")
    mp = Path(tempfile.mkdtemp(prefix="sqsh_"))
    subprocess.run(["squashfuse", str(sqsh), str(mp)], check=True)
    try:
        yield mp
    finally:
        subprocess.run(["fusermount", "-u", str(mp)], check=False)
        try:
            mp.rmdir()
        except OSError:
            pass


# ── Tabular feature construction ─────────────────────────────────────────────

def _load_patients(patients_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(patients_csv, usecols=["subject_id", "gender", "anchor_age"])
    df["sex_binary"] = (df["gender"] == "F").astype(np.float32)
    df["age"] = df["anchor_age"].astype(np.float32)
    return df[["subject_id", "age", "sex_binary"]]


def build_tabular_matrix(
    sqsh_root: Path,
    split: str,
    patients: pd.DataFrame,
    lab_features: Optional[pd.DataFrame],
    icd_features: Optional[pd.DataFrame],
) -> np.ndarray:
    """Return a float32 array of shape (N_split, TAB_DIM) with NaN→0 for labs."""
    meta = pd.read_csv(
        sqsh_root / f"{split}_metadata.csv",
        usecols=["sample_id", "subject_id"],
    )
    n = len(meta)

    # ---- demographics -------------------------------------------------------
    meta = meta.merge(patients, on="subject_id", how="left")
    assert len(meta) == n, "Patient merge expanded rows – duplicate subject_ids"

    # ---- labs ---------------------------------------------------------------
    for col in LAB_COLS:
        meta[col] = np.nan
        meta[f"{col}_missing"] = 1.0

    if lab_features is not None:
        split_labs = lab_features[lab_features["split"] == split].copy()
        meta = meta.merge(
            split_labs[["sample_id"] + LAB_COLS],
            on="sample_id",
            how="left",
            suffixes=("_base", ""),
        )
        # drop the _base columns that come from the pre-populated NaN cols
        for col in LAB_COLS:
            if f"{col}_base" in meta.columns:
                meta[col] = meta[col].combine_first(meta[f"{col}_base"])
                meta.drop(columns=[f"{col}_base"], inplace=True)
        assert len(meta) == n, "Lab merge expanded rows"
        for col in LAB_COLS:
            meta[f"{col}_missing"] = meta[col].isna().astype(np.float32)
        meta[LAB_COLS] = meta[LAB_COLS].fillna(0.0)

    # ---- ICD flags ----------------------------------------------------------
    for col in ICD_COLS:
        meta[col] = 0.0

    if icd_features is not None:
        split_icd = icd_features[icd_features["split"] == split].copy()
        meta = meta.merge(
            split_icd[["sample_id"] + ICD_COLS],
            on="sample_id",
            how="left",
            suffixes=("_base", ""),
        )
        for col in ICD_COLS:
            if f"{col}_base" in meta.columns:
                meta[col] = meta[col].combine_first(meta[f"{col}_base"])
                meta.drop(columns=[f"{col}_base"], inplace=True)
        assert len(meta) == n, "ICD merge expanded rows"
        meta[ICD_COLS] = meta[ICD_COLS].fillna(0.0)

    # ---- assemble -----------------------------------------------------------
    matrix = meta[TAB_COLS].values.astype(np.float32)
    return matrix


# ── Dataset ──────────────────────────────────────────────────────────────────

class ECGTabularDataset(Dataset):
    """Loads ECG .npy files from a squashfs-mounted split alongside tabular features."""

    def __init__(
        self,
        manifest_dir: Path,
        labels: np.ndarray,
        tabular: np.ndarray,
        ecg_mean: np.ndarray,
        ecg_std: np.ndarray,
    ):
        self.manifest_dir = manifest_dir
        self.labels = labels.astype(np.float32)
        self.tabular = tabular.astype(np.float32)
        # (12, 1) for broadcasting over time axis
        self.mean = ecg_mean.reshape(12, 1).astype(np.float32)
        self.std = np.clip(ecg_std.reshape(12, 1).astype(np.float32), 1e-8, None)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        ecg = np.load(self.manifest_dir / f"sample_{idx:06d}.npy")  # (12, 5000)
        ecg = (ecg - self.mean) / self.std
        return (
            torch.from_numpy(ecg),           # (12, 5000) float32
            torch.from_numpy(self.tabular[idx]),  # (TAB_DIM,) float32
            torch.tensor(self.labels[idx]),   # scalar float32
        )


# ── Model ────────────────────────────────────────────────────────────────────

class ECGTabularFusionModel(nn.Module):
    """Wraps a pretrained ECG encoder with a tabular branch and fusion head."""

    def __init__(
        self,
        ecg_encoder,            # ECGTransformerModel (backbone)
        ecg_embed_dim: int,     # 768
        tab_dim: int,           # 25
        tab_proj_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.ecg_encoder = ecg_encoder
        self.ecg_dropout = nn.Dropout(dropout)

        # Tabular branch
        self.tab_proj = nn.Sequential(
            nn.BatchNorm1d(tab_dim),
            nn.Linear(tab_dim, tab_proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Fusion head
        fused_dim = ecg_embed_dim + tab_proj_dim
        self.head = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # Initialise new parameters
        for module in [self.tab_proj, self.head]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.constant_(layer.bias, 0.0)

    def forward(self, source: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        """
        source : (B, 12, 5000)
        tab    : (B, tab_dim)
        returns: (B,) logits
        """
        # --- ECG encoding ----------------------------------------------------
        res = self.ecg_encoder(source=source)   # {"x": (B, T, D), "padding_mask": ...}
        x = res["x"]                            # (B, T, D=768)
        padding_mask = res.get("padding_mask")

        x = self.ecg_dropout(x)
        if padding_mask is not None and padding_mask.any():
            x = x.clone()
            x[padding_mask] = 0.0

        # Mean pooling over time (ignoring zero-padded positions)
        denom = (x != 0).sum(dim=1).clamp(min=1).float()   # (B, D)
        ecg_emb = x.sum(dim=1) / denom                      # (B, D)

        # --- Tabular projection ----------------------------------------------
        tab_emb = self.tab_proj(tab)            # (B, tab_proj_dim)

        # --- Fusion ----------------------------------------------------------
        fused = torch.cat([ecg_emb, tab_emb], dim=1)   # (B, D+tab_proj_dim)
        logit = self.head(fused).squeeze(1)             # (B,)
        return logit


# ── Checkpoint loading ────────────────────────────────────────────────────────

def load_ecg_encoder(checkpoint_path: Path, device: torch.device):
    """Load the ECGTransformerModel encoder from a fine-tuned checkpoint."""
    from omegaconf import OmegaConf, DictConfig

    state = torch.load(checkpoint_path, map_location="cpu")
    cfg = state["cfg"]
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)
    model_cfg = cfg.model
    if isinstance(model_cfg, DictConfig):
        OmegaConf.set_struct(model_cfg, False)
    model_cfg.no_pretrained_weights = True

    # Build the full classifier (encoder + proj head), then extract encoder only
    classifier = ECGTransformerClassificationModel.build_model(model_cfg, task=None)
    missing, unexpected = classifier.load_state_dict(state["model"], strict=False)
    if missing:
        print(f"[WARN] missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[WARN] unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    # Return the raw ECGTransformerModel (the backbone inside the finetuning wrapper)
    encoder = classifier.encoder
    encoder.to(device)
    return encoder, 768   # ECG-FM uses embed_dim=768


# ── Evaluation ────────────────────────────────────────────────────────────────

def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    thresholds = np.linspace(0.05, 0.95, 181)
    best_thr, best_f1 = 0.5, 0.0
    for thr in thresholds:
        f1 = f1_score(y_true, y_prob >= thr, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return float(best_thr)


@torch.no_grad()
def run_inference(model, loader, device, use_amp: bool = False):
    model.eval()
    probs, labels = [], []
    for ecg, tab, y in loader:
        ecg, tab = ecg.to(device), tab.to(device)
        with autocast(enabled=use_amp):
            logit = model(ecg, tab)
        probs.append(torch.sigmoid(logit).cpu().float().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def evaluate(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    auroc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    best_thr = find_best_f1_threshold(y_true, y_prob)
    y_pred = (y_prob >= best_thr).astype(int)
    results = {
        "model": name,
        "auroc": round(float(auroc), 4),
        "auprc": round(float(auprc), 4),
        "threshold_05": {
            "precision": round(float(precision_score(y_true, y_prob >= 0.5, zero_division=0)), 4),
            "recall":    round(float(recall_score(y_true, y_prob >= 0.5, zero_division=0)), 4),
            "f1":        round(float(f1_score(y_true, y_prob >= 0.5, zero_division=0)), 4),
        },
        "threshold_optimal": {
            "threshold": round(best_thr, 3),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1":        round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        },
    }
    print(f"\n{'='*60}")
    print(f"EVALUATION — {name}")
    print(f"{'='*60}")
    print(f"  AUROC : {auroc:.4f}")
    print(f"  AUPRC : {auprc:.4f}")
    print(f"  F1@0.5: {results['threshold_05']['f1']:.4f}  "
          f"(P={results['threshold_05']['precision']:.4f}  "
          f"R={results['threshold_05']['recall']:.4f})")
    print(f"  F1@{best_thr:.3f}: {results['threshold_optimal']['f1']:.4f}  "
          f"(P={results['threshold_optimal']['precision']:.4f}  "
          f"R={results['threshold_optimal']['recall']:.4f})")
    print(f"{'='*60}\n")
    return results


# ── LR scheduler ─────────────────────────────────────────────────────────────

def get_lr_scheduler(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup → cosine decay."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ── Config loading ────────────────────────────────────────────────────────────

def load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def deep_get(d: dict, key: str, default=None):
    """Dot-separated key lookup in nested dict."""
    parts = key.split(".")
    for p in parts:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="End-to-end ECG + tabular fusion training"
    )
    parser.add_argument("--config", required=True, type=Path,
                        help="Path to YAML config file")
    # Allow config overrides from CLI
    parser.add_argument("--sqsh", type=Path)
    parser.add_argument("--stats_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--patients_csv", type=Path)
    parser.add_argument("--lab_csv", type=Path)
    parser.add_argument("--icd_csv", type=Path)
    parser.add_argument("--save_dir", type=Path)
    parser.add_argument("--results_dir", type=Path)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--max_epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--backbone_lr", type=float)
    parser.add_argument("--head_lr", type=float)
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--warmup_steps", type=int)
    parser.add_argument("--freeze_backbone_steps", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no_amp", action="store_true",
                        help="Disable automatic mixed precision")
    args = parser.parse_args()

    # ---- load config --------------------------------------------------------
    cfg = load_config(args.config)

    def _c(dotkey, cli_val, default=None):
        return cli_val if cli_val is not None else deep_get(cfg, dotkey, default)

    sqsh           = Path(_c("data.sqsh", args.sqsh))
    _stats_dir_raw = _c("data.stats_dir", args.stats_dir)
    stats_dir      = Path(_stats_dir_raw) if _stats_dir_raw not in (None, "null", "") else None
    ckpt_path      = Path(_c("data.checkpoint", args.checkpoint))
    patients_csv   = Path(_c("data.patients_csv", args.patients_csv))
    lab_csv_path   = _c("data.lab_csv", args.lab_csv)
    icd_csv_path   = _c("data.icd_csv", args.icd_csv)
    save_dir       = Path(_c("output.save_dir", args.save_dir))
    results_dir    = Path(_c("output.results_dir", args.results_dir))
    batch_size     = int(_c("train.batch_size", args.batch_size, 128))
    max_epochs     = int(_c("train.max_epochs", args.max_epochs, 40))
    patience       = int(_c("train.patience", args.patience, 5))
    backbone_lr    = float(_c("train.backbone_lr", args.backbone_lr, 1e-5))
    head_lr        = float(_c("train.head_lr", args.head_lr, 1e-3))
    weight_decay   = float(_c("train.weight_decay", args.weight_decay, 1e-4))
    warmup_steps   = int(_c("train.warmup_steps", args.warmup_steps, 500))
    freeze_steps   = int(_c("train.freeze_backbone_steps", args.freeze_backbone_steps, 500))
    dropout        = float(_c("model.dropout", args.dropout, 0.2))
    tab_proj_dim   = int(deep_get(cfg, "model.tab_proj_dim", 128))
    hidden_dim     = int(deep_get(cfg, "model.hidden_dim", 256))
    num_workers    = int(_c("train.num_workers", args.num_workers, 4))
    seed           = int(_c("train.seed", args.seed, 42))
    use_amp        = not args.no_amp and bool(deep_get(cfg, "train.use_amp", True))

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  AMP: {use_amp}")

    save_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ---- load normalization stats (optional) --------------------------------
    if stats_dir is not None:
        ecg_mean = np.loadtxt(stats_dir / "mean.txt")   # (12,)
        ecg_std  = np.loadtxt(stats_dir / "std.txt")    # (12,)
        print(f"[INFO] ECG normalisation: mean={ecg_mean[:3]} std={ecg_std[:3]}")
    else:
        # Original 5s OGB pipeline used normalize=false; use identity transform
        ecg_mean = np.zeros(12, dtype=np.float32)
        ecg_std  = np.ones(12, dtype=np.float32)
        print("[INFO] ECG normalisation: disabled (mean=0, std=1)")

    # ---- load tabular feature sources ---------------------------------------
    patients = _load_patients(patients_csv)
    lab_features = pd.read_csv(lab_csv_path) if lab_csv_path else None
    icd_features = pd.read_csv(icd_csv_path) if icd_csv_path else None

    print(f"[INFO] {TAB_DIM} tabular features: {TAB_COLS}")
    if lab_features is not None:
        print(f"[INFO] Lab features loaded: {len(lab_features):,} rows")
    if icd_features is not None:
        print(f"[INFO] ICD features loaded: {len(icd_features):,} rows")

    # ---- mount squashfs and build datasets ----------------------------------
    print(f"[INFO] Mounting {sqsh} ...")
    with mount_sqsh(sqsh) as sqsh_root:
        datasets = {}
        for split in ("train", "val", "test"):
            labels   = np.load(sqsh_root / f"{split}_labels/y.npy")
            tab_mat  = build_tabular_matrix(
                sqsh_root, split, patients, lab_features, icd_features
            )
            datasets[split] = ECGTabularDataset(
                manifest_dir = sqsh_root / f"{split}_manifest",
                labels       = labels,
                tabular      = tab_mat,
                ecg_mean     = ecg_mean,
                ecg_std      = ecg_std,
            )
            print(f"  {split:5s}: {len(datasets[split]):>7,}  pos={int(labels.sum()):>6,}  "
                  f"tab NaN-free={np.isfinite(tab_mat).all()}")

        pos_weight_val = float(
            open(sqsh_root / "train_labels/pos_weight.txt").read().strip()
        )
        print(f"[INFO] pos_weight = {pos_weight_val:.4f}")

        train_loader = DataLoader(
            datasets["train"], batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
        )
        val_loader = DataLoader(
            datasets["val"], batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
        )
        test_loader = DataLoader(
            datasets["test"], batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
        )

        # ---- build model ----------------------------------------------------
        print(f"[INFO] Loading ECG backbone from {ckpt_path}")
        ecg_encoder, ecg_embed_dim = load_ecg_encoder(ckpt_path, device)

        model = ECGTabularFusionModel(
            ecg_encoder   = ecg_encoder,
            ecg_embed_dim = ecg_embed_dim,
            tab_dim       = TAB_DIM,
            tab_proj_dim  = tab_proj_dim,
            hidden_dim    = hidden_dim,
            dropout       = dropout,
        ).to(device)

        # Count parameters
        backbone_params = sum(p.numel() for p in model.ecg_encoder.parameters())
        head_params     = sum(
            p.numel() for p in list(model.tab_proj.parameters()) + list(model.head.parameters())
        )
        print(f"[INFO] Backbone params: {backbone_params:,}  Head params: {head_params:,}")

        # ---- optimiser with differential LR ---------------------------------
        optimizer = torch.optim.AdamW(
            [
                {"params": model.ecg_encoder.parameters(), "lr": backbone_lr},
                {"params": model.ecg_dropout.parameters(), "lr": head_lr},
                {"params": model.tab_proj.parameters(),    "lr": head_lr},
                {"params": model.head.parameters(),        "lr": head_lr},
            ],
            weight_decay=weight_decay,
        )

        total_steps = max_epochs * len(train_loader)
        scheduler   = get_lr_scheduler(optimizer, warmup_steps, total_steps)
        scaler      = GradScaler(enabled=use_amp)

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], device=device)
        )

        # ---- training loop --------------------------------------------------
        best_val_auprc = 0.0
        patience_counter = 0
        global_step = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            epoch_loss = 0.0
            t0 = time.time()

            # Freeze/unfreeze backbone based on global_step
            if global_step < freeze_steps:
                for p in model.ecg_encoder.parameters():
                    p.requires_grad_(False)
            else:
                for p in model.ecg_encoder.parameters():
                    p.requires_grad_(True)

            for ecg, tab, y in train_loader:
                # Unfreeze backbone after freeze_steps
                if global_step == freeze_steps:
                    for p in model.ecg_encoder.parameters():
                        p.requires_grad_(True)
                    print(f"[Step {global_step}] Backbone unfrozen.")

                ecg, tab, y = ecg.to(device), tab.to(device), y.to(device)

                optimizer.zero_grad()
                with autocast(enabled=use_amp):
                    logit = model(ecg, tab)
                    loss  = criterion(logit, y)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                epoch_loss += loss.item()
                global_step += 1

            avg_loss = epoch_loss / len(train_loader)

            # ---- validation -------------------------------------------------
            val_prob, val_true = run_inference(model, val_loader, device, use_amp)
            val_auroc = roc_auc_score(val_true, val_prob)
            val_auprc = average_precision_score(val_true, val_prob)

            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{max_epochs}  "
                f"loss={avg_loss:.4f}  "
                f"val_auroc={val_auroc:.4f}  val_auprc={val_auprc:.4f}  "
                f"({elapsed:.0f}s)  lr_backbone={scheduler.get_last_lr()[0]:.2e}"
            )

            # ---- checkpoint -------------------------------------------------
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
                save_dir / "checkpoint_last.pt",
            )
            if val_auprc > best_val_auprc:
                best_val_auprc = val_auprc
                patience_counter = 0
                torch.save(
                    {"epoch": epoch, "val_auprc": val_auprc, "model": model.state_dict()},
                    save_dir / "checkpoint_best.pt",
                )
                print(f"  *** New best val AUPRC: {val_auprc:.4f} (saved checkpoint_best.pt)")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"[Early stopping] No improvement for {patience} epochs. Stopping.")
                    break

        # ---- load best checkpoint and evaluate on test ----------------------
        print(f"\n[INFO] Loading best checkpoint (val AUPRC={best_val_auprc:.4f}) ...")
        best_state = torch.load(save_dir / "checkpoint_best.pt", map_location=device)
        model.load_state_dict(best_state["model"])

        val_prob,  val_true  = run_inference(model, val_loader,  device, use_amp)
        test_prob, test_true = run_inference(model, test_loader, device, use_amp)

        val_results  = evaluate("ECGTabularFusion (val)",  val_true,  val_prob)
        test_results = evaluate("ECGTabularFusion (test)", test_true, test_prob)

        output = {
            "val":  val_results,
            "test": test_results,
            "best_epoch": int(best_state["epoch"]),
            "hyperparams": {
                "backbone_lr":    backbone_lr,
                "head_lr":        head_lr,
                "weight_decay":   weight_decay,
                "batch_size":     batch_size,
                "dropout":        dropout,
                "tab_proj_dim":   tab_proj_dim,
                "hidden_dim":     hidden_dim,
                "warmup_steps":   warmup_steps,
                "freeze_steps":   freeze_steps,
                "checkpoint":     str(ckpt_path),
            },
        }
        results_path = results_dir / "ecg_tabular_fusion_results.json"
        with open(results_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
