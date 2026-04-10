#!/usr/bin/env python3
"""
generate_kong_dataset.py
Kong et al. TVT 2022 架構的訓練資料生成

每筆樣本：
  xd   : local TX 基帶訊號 (complex, length L)
  yd   : analog SIC 後的 ADC 訊號 (complex, length L)
  label: 乾淨的 remote TX 訊號 (complex, length L)

使用你現有的 run_sdd_final.py pipeline 生成訊號對。
訓練完成後 MLP 接進 toy_digital 那條線替換 MP。
"""

import os, sys, json, random, subprocess
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
import re

sys.path.insert(0, os.getcwd())

# ── 參數 ──────────────────────────────────────────────────────────────────
ROOT_DIR       = "data/div2k_robust"
NTSCC_CKPT     = "checkpoints/PSNR_SNR=10_gaussian/ntscc_hyperprior_quality_4_psnr.pth"
TARGET_LEN     = 8192          # 截斷/補零長度（你的訊號實際長度）
MEST           = 13            # memory length（對應 Kong et al. Table IV）
NUM_TRAIN      = 2000
NUM_VAL        = 200
# Kong et al. 的 SIC 在 toy analog（50dB oracle）後才跑，
# 所以這裡資料生成也用 toy analog，和 toy_digital 那條線一致
RSI_SCALE      = 3150000.0     # 訓練時固定一個重度值即可
SEED           = 42
# ────────────────────────────────────────────────────────────────────────────


def load_complex(path, target_len=TARGET_LEN):
    sig = np.load(path).flatten().astype(np.complex64)
    if len(sig) < target_len:
        sig = np.pad(sig, (0, target_len - len(sig)))
    else:
        sig = sig[:target_len]
    return sig


def to_real2ch(sig):
    """complex (L,) -> float32 (2, L)"""
    return np.stack([sig.real, sig.imag], axis=0).astype(np.float32)


def collect_pairs(split, max_pairs=None):
    local_dir  = Path(ROOT_DIR) / split / "local"
    remote_dir = Path(ROOT_DIR) / split / "remote"
    local_imgs  = sorted(local_dir.glob("*.png"))
    remote_imgs = sorted(remote_dir.glob("*.png"))
    pairs = list(zip(local_imgs, remote_imgs))
    if max_pairs:
        pairs = pairs[:max_pairs]
    return pairs


def run_toy_analog(local_img, remote_img, rsi_scale):
    """跑 toy analog（50dB oracle）並回傳 xd, yd, label"""
    cfg_path = Path("config.py")
    orig = cfg_path.read_text()
    new  = re.sub(r"RSI_SCALE\s*=\s*[\d.]+", f"RSI_SCALE = {rsi_scale}", orig)
    cfg_path.write_text(new)

    try:
        cmd = [
            "python", "run_sdd_final.py",
            "--local",     str(local_img),
            "--remote",    str(remote_img),
            "--rsi-scale", str(rsi_scale),
            "--toy-analog",          # 50dB oracle analog
            "--no-digital-sic",      # 不跑數位，只要類比輸出
            "--no-normalize",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None
    finally:
        cfg_path.write_text(orig)

    try:
        xd    = load_complex("bridge_tx/x_tx.npy")          # local TX
        yd    = load_complex("bridge/y_adc.npy")             # analog 後
        label = load_complex("bridge_tx_remote/x_tx.npy")   # clean remote
        return xd, yd, label
    except Exception:
        return None


def make_features(xd, yd, mest=MEST):
    """
    Kong et al. Eq.(7) NN input preprocessor:
      fi = Re(ĥi * xd[n - i/2])  if i odd
      fi = Im(ĥi * xd[n - i/2])  if i even

    簡化版：直接用 xd 的 sliding window 作為線性特徵輸入，
    ĥl 由 LS 估計，然後做 element-wise product。

    輸入 (2, L) real → 輸出 (2*mest*2, L) real
    (real + imag 兩路，共 mest 個 tap，乘以 xd 的 real+imag)
    """
    L = xd.shape[0]
    # LS 估計線性 SI channel 係數 ĥl (mest taps, complex)
    # 建 regression matrix X: (L-mest, mest)
    X = np.zeros((L - mest, mest), dtype=np.complex64)
    for i in range(mest):
        X[:, i] = xd[mest - 1 - i: L - 1 - i]
    y_trunc = yd[mest:]
    # LS: ĥl = (X^H X)^{-1} X^H y
    try:
        hl, _, _, _ = np.linalg.lstsq(X, y_trunc, rcond=None)
    except Exception:
        hl = np.zeros(mest, dtype=np.complex64)

    # NN input: element-wise product ĥl[i] * xd[n-i]，取 real+imag
    # shape: (2*mest, L-mest)
    feats = []
    for i in range(mest):
        prod = hl[i] * xd[mest - 1 - i: L - 1 - i]
        feats.append(prod.real.astype(np.float32))
        feats.append(prod.imag.astype(np.float32))
    feat_arr = np.stack(feats, axis=0)  # (2*mest, L-mest)

    # yd 也截同樣長度
    yd_trunc = np.stack([yd[mest:].real, yd[mest:].imag], axis=0)  # (2, L-mest)
    label_trunc = None  # 在外面處理

    return feat_arr, yd_trunc, hl


def generate_split(split, num_pairs, rsi_scale, seed):
    random.seed(seed)
    np.random.seed(seed)

    pairs = collect_pairs(split)
    if not pairs:
        print(f"⚠️  找不到 {split} 資料，跳過")
        return []

    # 隨機抽取（有放回）
    selected = [random.choice(pairs) for _ in range(num_pairs)]

    dataset = []
    errors  = 0

    for local_img, remote_img in tqdm(selected, desc=f"[{split}]"):
        result = run_toy_analog(local_img, remote_img, rsi_scale)
        if result is None:
            errors += 1
            continue

        xd, yd, label = result
        feat_arr, yd_trunc, hl = make_features(xd, yd)

        # label 截對齊
        L_trunc = feat_arr.shape[1]
        label_trunc = np.stack([
            label[MEST: MEST + L_trunc].real,
            label[MEST: MEST + L_trunc].imag,
        ], axis=0)

        dataset.append({
            "feat":  torch.from_numpy(feat_arr),        # (2*mest, L_trunc)
            "yd":    torch.from_numpy(yd_trunc),         # (2, L_trunc)
            "label": torch.from_numpy(label_trunc),      # (2, L_trunc)
        })

    print(f"  {split}: {len(dataset)} 筆成功，{errors} 筆失敗")
    return dataset


def main():
    print("=" * 60)
    print("Kong et al. TVT 2022 - 訓練資料生成")
    print(f"  mest={MEST}, target_len={TARGET_LEN}")
    print(f"  train={NUM_TRAIN}, val={NUM_VAL}")
    print(f"  RSI_SCALE={RSI_SCALE}")
    print("=" * 60)

    train_data = generate_split("train", NUM_TRAIN, RSI_SCALE, SEED)
    val_data   = generate_split("val",   NUM_VAL,   RSI_SCALE, SEED + 1)

    torch.save(train_data, "kong_dataset_train.pt")
    torch.save(val_data,   "kong_dataset_val.pt")

    print(f"\n✅ 儲存完成")
    print(f"   kong_dataset_train.pt  ({len(train_data)} 筆)")
    print(f"   kong_dataset_val.pt    ({len(val_data)} 筆)")


if __name__ == "__main__":
    main()