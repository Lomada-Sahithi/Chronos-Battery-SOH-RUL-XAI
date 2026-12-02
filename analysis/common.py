"""Shared helpers: data loading, Chronos-T5-Tiny tokenization/encoding and the BatteryTSFMv3 model.

Set the environment variable HUST_DATA to the folder that contains the HUST *.pkl files
(e.g. .../nsc7hnsg4s-2/our_data/our_data). Only needed by scripts that read raw cycles.
"""
import os
import pickle

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
WEIGHTS = os.path.join(ROOT, "weights")
DATA = os.environ.get("HUST_DATA", os.path.join(ROOT, "data", "our_data"))

FEAT = ["Current (mA)", "Voltage (V)", "Capacity (mAh)", "Time (s)"]
# Training-set normalization statistics (from the notebook, Step 21-24)
X_MEAN = np.array([-3002.0718, 3.075609, 467.45786, 2435.655], dtype=np.float32)
X_STD = np.array([1349.8943, 0.17217909, 307.97537, 535.13073], dtype=np.float32)
SOH_MEAN, SOH_STD = 91.226387, 7.324405
RUL_MEAN, RUL_STD = 963.868103, 597.238647


def read_split():
    split = {"train": [], "validation": [], "test": []}
    with open(os.path.join(ROOT, "splits", "battery_split.csv")) as f:
        next(f)
        for line in f:
            cell, s = line.strip().split(",")
            split[s].append(cell)
    return split


SPLIT = read_split()
TRAIN, VAL, TEST = SPLIT["train"], SPLIT["validation"], SPLIT["test"]


def load_cycles(bid, cycles=None):
    """Discharge segments of one cell, resampled to 256 points and z-scored: {cycle: (256, 4)}."""
    b = pickle.load(open(os.path.join(DATA, f"{bid}.pkl"), "rb"))[bid]
    out = {}
    for cyc in sorted(b["data"].keys()):
        df = b["data"][cyc]
        st = df["Status"].astype(str).str.lower()
        arr = df.loc[st.str.contains("discharge"), FEAT].values.astype(np.float32)
        if len(arr) < 2:
            continue
        if cycles is not None and cyc not in cycles:
            continue
        xo, xn = np.linspace(0, 1, len(arr)), np.linspace(0, 1, 256)
        x = np.stack([np.interp(xn, xo, arr[:, k]) for k in range(4)], 1)
        out[cyc] = ((x - X_MEAN) / X_STD).astype(np.float32)
    return out


_t5 = None


def encode(cap):
    """Frozen Chronos-T5-Tiny encoder embedding of z-scored capacity curves (N, 256) -> (N, 256, 256).

    Replicates the default MeanScaleUniformBins tokenizer: mean-absolute scaling, 4,093 uniform
    bins in [-15, 15], token ids offset by 2 (PAD=0, EOS=1), EOS appended; the EOS embedding is dropped.
    """
    global _t5
    if _t5 is None:
        from transformers import T5ForConditionalGeneration
        _t5 = T5ForConditionalGeneration.from_pretrained("amazon/chronos-t5-tiny").eval()
    ctx = torch.as_tensor(cap, dtype=torch.float32)
    scale = ctx.abs().mean(1, keepdim=True)
    scale[~(scale > 0)] = 1.0
    centers = torch.linspace(-15, 15, 4096 - 2 - 1)
    bnd = torch.cat([torch.tensor([-1e20]), (centers[1:] + centers[:-1]) / 2, torch.tensor([1e20])])
    ids = (torch.bucketize(ctx / scale, bnd, right=True) + 2).clamp(0, 4095)
    ids = torch.cat([ids, torch.ones(len(ids), 1, dtype=ids.dtype)], 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            h = _t5.encoder(input_ids=ids[i:i + 64], attention_mask=torch.ones_like(ids[i:i + 64])).last_hidden_state
            out.append(h[:, :-1, :])
    return torch.cat(out).half().float()  # chunks were stored in float16 in the notebook


class BatteryTSFMv3(nn.Module):
    """124,802 trainable parameters."""

    def __init__(s, chronos_dim=256, raw_input_dim=4, raw_hidden_dim=64, adapter_hidden=256, adapter_dim=128, shared_dim=64):
        super().__init__()
        s.raw_projection = nn.Sequential(nn.Linear(raw_input_dim, raw_hidden_dim), nn.GELU(), nn.LayerNorm(raw_hidden_dim))
        s.adapter_1 = nn.Sequential(nn.Linear(chronos_dim + raw_hidden_dim, adapter_hidden), nn.GELU(), nn.LayerNorm(adapter_hidden), nn.Dropout(0.1))
        s.adapter_2 = nn.Sequential(nn.Linear(adapter_hidden, adapter_dim), nn.GELU(), nn.LayerNorm(adapter_dim))
        s.shared = nn.Sequential(nn.Linear(adapter_dim, shared_dim), nn.GELU(), nn.LayerNorm(shared_dim))
        s.soh_head = nn.Linear(shared_dim, 1)
        s.rul_head = nn.Linear(shared_dim, 1)

    def forward(s, c, r):
        h2 = s.adapter_2(s.adapter_1(torch.cat([c, s.raw_projection(r)], -1)))
        sh = s.shared(h2.mean(1))
        return s.soh_head(sh), s.rul_head(sh), h2


def load_model(path=None):
    m = BatteryTSFMv3()
    sd = torch.load(path or os.path.join(WEIGHTS, "best_v3_final.pt"), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    m.load_state_dict(sd)
    return m.eval()


def predict(m, c, r):
    """Returns SOH (%) and RUL (cycles) in original units."""
    with torch.no_grad():
        a, b, _ = m(c, r)
    return a.numpy().ravel() * SOH_STD + SOH_MEAN, b.numpy().ravel() * RUL_STD + RUL_MEAN
