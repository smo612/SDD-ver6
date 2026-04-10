#!/usr/bin/env python3
"""
fast_diffusion_dataset_multiscale.py - MP-guided target 版本

核心差異（對比 VER5 失敗版）：
  輕度樣本（rsi <= RSI_LIGHT_THRESHOLD）的 target 改成 MP 輸出
  重度樣本的 target 維持原始 x_remote

訓練資料規格：
  train: 3000 筆（REPEATS=1）
  val:   300 筆
  RSI 分佈：100K/250K/1M/3.15M/10M，重度佔比 55%
"""
import os, sys, json, glob, subprocess, random
import numpy as np
import torch
from tqdm import tqdm
from PIL import Image
from pathlib import Path
import re

sys.path.insert(0, os.getcwd())
from src.pipelines.tx_semantic import SemanticTX

ROOT_DIR   = "data/div2k_robust"
NTSCC_CKPT = "checkpoints/PSNR_SNR=10_gaussian/ntscc_hyperprior_quality_4_psnr.pth"
TARGET_LEN = 8704

RSI_SCALE_LIST = [100000, 250000, 1000000, 3150000, 10000000]
RSI_WEIGHTS    = [0.08,   0.12,   0.25,    0.35,    0.20]

# rsi <= 這個值時，target 改用 MP 輸出（sinr_ana > 14.5 dB 的輕度區）
RSI_LIGHT_THRESHOLD = 250000

REPEATS_PER_IMAGE = 1
SEED = 2025


def process_complex_to_1d(signal, target_len=TARGET_LEN):
    signal = np.asarray(signal).flatten()
    if len(signal) < target_len:
        signal = np.pad(signal, (0, target_len - len(signal)), mode="constant")
    elif len(signal) > target_len:
        signal = signal[:target_len]
    return torch.from_numpy(np.stack([
        np.real(signal).astype(np.float32),
        np.imag(signal).astype(np.float32)
    ], axis=0))


def load_and_resize(img_path):
    img = Image.open(img_path).convert('RGB')
    img = img.resize((128, 128), Image.Resampling.LANCZOS)
    return np.array(img).astype(np.float32) / 255.0


def set_rsi_in_config(cfg_path, rsi_scale):
    cfg_orig = cfg_path.read_text()
    cfg_new = re.sub(r'RSI_SCALE\s*=\s*[\d.]+', f'RSI_SCALE = {rsi_scale}', cfg_orig)
    cfg_new = re.sub(r'AUX_DISABLE_IQPA\s*=\s*(True|False)', 'AUX_DISABLE_IQPA = False', cfg_new)
    cfg_path.write_text(cfg_new)
    return cfg_orig


def run_mp():
    res = subprocess.run(
        "python run_digital_sic.py --backend mp",
        shell=True, capture_output=True, text=True
    )
    return res.returncode == 0


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    print(f"RSI list   : {RSI_SCALE_LIST}")
    print(f"RSI weights: {RSI_WEIGHTS}")
    print(f"輕度閾值   : rsi <= {RSI_LIGHT_THRESHOLD} 用 MP 輸出當 target")

    for d in ['bridge_tx', 'bridge_tx_remote', 'bridge', 'bridge_digital']:
        os.makedirs(d, exist_ok=True)

    cfg_path = Path('config.py')
    cfg_orig = cfg_path.read_text()

    try:
        print("載入 NTSCC 預訓練模型...")
        tx_model = SemanticTX(ntscc_ckpt=NTSCC_CKPT, normalize_power=True)

        MAX_PAIRS = {'train': 3000, 'val': 300}

        for split in ['train', 'val']:
            local_imgs  = sorted(glob.glob(os.path.join(ROOT_DIR, split, "local",  "*.png")))
            remote_imgs = sorted(glob.glob(os.path.join(ROOT_DIR, split, "remote", "*.png")))
            pairs = list(zip(local_imgs, remote_imgs))
            pairs = pairs[:MAX_PAIRS[split]]
            print(f"  [{split}] 取前 {len(pairs)} 對（資料夾共 {len(local_imgs)} 對）")

            if not pairs:
                print(f"找不到 {split} 圖片，跳過。")
                continue

            repeats = REPEATS_PER_IMAGE if split == 'train' else 1
            dataset = []
            error_count = 0
            mp_used = 0
            rsi_counts = {s: 0 for s in RSI_SCALE_LIST}

            print(f"\n{split}（{len(pairs)} 對 × {repeats} 次）...")

            for repeat_idx in range(repeats):
                for loc_path, rem_path in tqdm(pairs, desc=f"{split.upper()} {repeat_idx+1}/{repeats}"):
                    try:
                        rsi = random.choices(RSI_SCALE_LIST, weights=RSI_WEIGHTS, k=1)[0]
                        set_rsi_in_config(cfg_path, rsi)

                        img_loc = load_and_resize(loc_path)
                        res_loc = tx_model.transmit(img_loc, cbr=1/16)
                        np.save('bridge_tx/x_tx.npy', res_loc['x_tx'])
                        with open('bridge_tx/meta_tx.json', 'w') as f:
                            json.dump(res_loc['meta'], f)

                        img_rem = load_and_resize(rem_path)
                        res_rem = tx_model.transmit(img_rem, cbr=1/16)
                        np.save('bridge_tx_remote/x_tx.npy', res_rem['x_tx'])
                        with open('bridge_tx_remote/meta_tx.json', 'w') as f:
                            json.dump(res_rem['meta'], f)

                        res = subprocess.run(
                            "python run_analog_semantic.py",
                            shell=True, capture_output=True, text=True
                        )
                        if res.returncode != 0:
                            error_count += 1
                            continue

                        # 決定 target
                        use_mp = (rsi <= RSI_LIGHT_THRESHOLD)
                        if use_mp:
                            mp_ok = run_mp()
                            if mp_ok and Path('bridge_digital/y_clean.npy').exists():
                                x_target_np = np.load('bridge_digital/y_clean.npy')
                                mp_used += 1
                            else:
                                x_target_np = np.load('bridge_tx_remote/x_tx.npy')
                        else:
                            x_target_np = np.load('bridge_tx_remote/x_tx.npy')

                        x_cond_np  = np.load('bridge_tx/x_tx.npy')
                        y_noisy_np = np.load('bridge/y_adc.npy')

                        scale = np.std(y_noisy_np) + 1e-8
                        dataset.append({
                            'target':    process_complex_to_1d(x_target_np / scale),
                            'cond':      process_complex_to_1d(x_cond_np   / scale),
                            'noisy':     process_complex_to_1d(y_noisy_np  / scale),
                            'rsi_scale': rsi,
                            'mp_target': use_mp,
                        })
                        rsi_counts[rsi] += 1

                    except Exception:
                        error_count += 1

            if dataset:
                out_name = f"sdd_diffusion_dataset_{split}.pt"
                torch.save(dataset, out_name)
                print(f"{split} 完成：{len(dataset)} 筆（失敗 {error_count}，MP target {mp_used} 筆）")
                print(f"RSI 分佈: { {k: v for k, v in rsi_counts.items()} }")

    finally:
        cfg_path.write_text(cfg_orig)
        print("config.py 已復原。")


if __name__ == "__main__":
    main()