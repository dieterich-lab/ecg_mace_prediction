#!/usr/bin/env python3
"""Job-local inputs for fine-tuning the MIMIC-IV ECG model on cohort v3.

Nothing is written to the project: everything goes into --scr (node-local /tmp of the
GPU job, deleted when the job ends). The archive itself is mounted read-only at
<scr>/archive with squashfuse by the job script.

  plan   : stream {split}.tsv out of the training archive (no extraction), keep the
           cohort-v3 ECGs in cohort order, write
             <scr>/data/{split}.tsv            root = <scr>/archive/{split}_manifest
             <scr>/data/{split}_labels/y.npy   corrected v3 labels
             <scr>/extract_list.txt            list of the archive files the cohort uses
  verify : after mounting, check every listed file exists and spot-check shapes
  config : compose the training config exactly as hydra_train.py does and compare
           it with the config stored in the GPU4 checkpoint; any difference outside
           data/output paths aborts the job
"""
import argparse
import io
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = "/prj/acribis/ecg_mace_prediction"
ARCHIVE = f"{ROOT}/archives/allcause_horizon_365d_data.sqsh"
COHORT = f"{ROOT}/data/mimic_cohort_v3"
GPU4 = f"{ROOT}/checkpoints/mimic_grid_365_allcause_regv2_simple/grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt"
SPLITS = ("train", "val", "test")
# keys that legitimately differ (where data are read from / outputs are written to)
PATH_KEYS = {"common.log_file", "task.data", "task.mean_path", "task.std_path", "task.label_file",
             "model.data", "checkpoint.save_dir"}


def cat(path: str) -> bytes:
    return subprocess.run(["unsquashfs", "-cat", ARCHIVE, path], capture_output=True, check=True).stdout


def plan(scr: str) -> None:
    K = pd.read_csv(f"{COHORT}/cohort_included.csv", usecols=["sample_id", "split", "label"])
    files = ["train_stats/mean.txt", "train_stats/std.txt"]
    for s in SPLITS:
        k = K[K.split == s].reset_index(drop=True)
        y = np.load(f"{COHORT}/{s}_labels.npy")
        assert len(y) == len(k) and np.array_equal(y.astype(int), k.label.to_numpy(int)), s
        lines = cat(f"{s}.tsv").decode().splitlines()
        rows = pd.DataFrame([l.split("\t") for l in lines[1:]], columns=["file", "size"])
        rows["sample_id"] = rows.file.str.replace(".npy", "", regex=False)
        assert rows.sample_id.is_unique
        sel = rows.set_index("sample_id").loc[k.sample_id]            # cohort order
        assert len(sel) == len(k)
        os.makedirs(f"{scr}/data/{s}_labels", exist_ok=False)
        with open(f"{scr}/data/{s}.tsv", "w") as fh:
            fh.write(f"{scr}/archive/{s}_manifest\n")
            for f, n in zip(sel.file, sel["size"]):
                fh.write(f"{f}\t{n}\n")
        np.save(f"{scr}/data/{s}_labels/y.npy", y.astype(np.float32))
        files += [f"{s}_manifest/{f}" for f in sel.file]
        print(f"{s}: {len(k):,} ECGs, MACE {100 * y.mean():.2f}%")
    with open(f"{scr}/extract_list.txt", "w") as fh:
        fh.write("\n".join(files) + "\n")
    print(f"files to unpack: {len(files):,}")


def verify(scr: str) -> None:
    rng = np.random.default_rng(0)
    for s in SPLITS:
        lines = open(f"{scr}/data/{s}.tsv").read().splitlines()
        root, names = lines[0], [l.split("\t")[0] for l in lines[1:]]
        missing = [n for n in names if not os.path.isfile(os.path.join(root, n))]
        assert not missing, f"{s}: {len(missing)} files missing, e.g. {missing[:3]}"
        y = np.load(f"{scr}/data/{s}_labels/y.npy")
        assert len(y) == len(names), s
        for i in rng.choice(len(names), 200, replace=False):
            a = np.load(os.path.join(root, names[i]))
            assert a.shape == (12, 2500) and a.dtype == np.float32, (s, names[i], a.shape, a.dtype)
        print(f"{s}: all {len(names):,} files present; 200 spot-checked (12, 2500) float32")
    for f in ("mean.txt", "std.txt"):
        assert os.path.isfile(f"{scr}/archive/train_stats/{f}")


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def config(overrides, allow: str = "") -> None:
    """allow: comma list of settings that may differ (grid search); they are reported,
    every other difference aborts."""
    allowed = {k for k in allow.split(",") if k}
    sys.path.insert(0, f"{ROOT}/fairseq-signals")
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from fairseq_signals.dataclass.configs import Config
    from fairseq_signals.dataclass.initialize import add_defaults, hydra_init

    hydra_init("config")
    with initialize_config_dir(config_dir=f"{ROOT}/configs/mimic", version_base=None):
        cfg = compose(config_name="mace_binary_allcause", overrides=list(overrides))
    cfg = OmegaConf.merge(OmegaConf.structured(Config), cfg)
    add_defaults(cfg)
    new = flat(OmegaConf.to_container(cfg, resolve=True, enum_to_str=True))
    ref = torch.load(GPU4, map_location="cpu", weights_only=False)["cfg"]
    ref = {k: (OmegaConf.to_container(v, resolve=True) if OmegaConf.is_config(v) else v) for k, v in dict(ref).items()}
    ref = flat(ref)
    sections = ("common.", "dataset.", "optimization.", "optimizer.", "lr_scheduler.", "criterion.", "task.", "model.", "checkpoint.")
    diffs, compared = [], 0
    for k in sorted(set(ref) | set(new)):
        if not k.startswith(sections) or k in PATH_KEYS:
            continue
        compared += k in ref and k in new
        a, b = ref.get(k, "<absent>"), new.get(k, "<absent>")
        if str(a) != str(b):
            diffs.append((k, a, b))
    only_new = [d for d in diffs if d[1] == "<absent>"]
    for k, a, b in [d for d in diffs if d[1] != "<absent>" and d[0] in allowed]:
        print(f"  grid: {k}: GPU4={a}  this run={b}")
    real = [d for d in diffs if d[1] != "<absent>" and d[0] not in allowed]
    for k, a, b in only_new:
        print(f"  info: {k} not in GPU4 config (newer code default) -> {b}")
    for k, a, b in real:
        print(f"  DIFF: {k}: GPU4={a}  v3={b}")
    if compared < 100:
        raise SystemExit(f"only {compared} settings compared -- config parsing failed, aborting")
    if real:
        raise SystemExit(f"{len(real)} setting(s) differ from the GPU4 run -- aborting")
    extra = " and the grid settings listed above" if any(d[0] in allowed for d in diffs) else ""
    print(f"config: {compared} settings compared, identical to the GPU4 run apart from data/output paths{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["plan", "verify", "config"])
    ap.add_argument("--scr")
    ap.add_argument("--allow", default="")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    {"plan": lambda: plan(a.scr), "verify": lambda: verify(a.scr),
     "config": lambda: config(a.overrides, a.allow)}[a.step]()


if __name__ == "__main__":
    main()
