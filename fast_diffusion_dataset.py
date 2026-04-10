#!/usr/bin/env python3
import os
import sys
import json
import glob
import subprocess
import numpy as np
import torch
from tqdm import tqdm
from PIL import Image
from pathlib import Path
import re

# 將當前目錄加入系統路徑以便載入 NTSCC
sys.path.insert(0, os.getcwd())
from src.pipelines.tx_semantic import SemanticTX

# ==========================================
# 參數設定
# ==========================================
ROOT_DIR = "data/div2k_robust"
RSI_SCALE = 3150000.0
NTSCC_CKPT = "checkpoints/PSNR_SNR=10_gaussian/ntscc_hyperprior_quality_4_psnr.pth"
TARGET_LEN = 8704

def process_complex_to_1d(signal, target_len=TARGET_LEN):
    """將複數訊號轉換成 1D Tensor"""
    signal = np.asarray(signal).flatten()
    if len(signal) < target_len:
        pad_size = target_len - len(signal)
        signal = np.pad(signal, (0, pad_size), mode="constant")
    elif len(signal) > target_len:
        signal = signal[:target_len]
    real_part = np.real(signal).astype(np.float32)
    imag_part = np.imag(signal).astype(np.float32)
    return torch.from_numpy(np.stack([real_part, imag_part], axis=0))

def load_and_resize(img_path):
    """讀取並縮放圖片，轉為 NTSCC 需要的 float32 格式"""
    img = Image.open(img_path).convert('RGB')
    img = img.resize((128, 128), Image.Resampling.LANCZOS)
    return np.array(img).astype(np.float32) / 255.0

def main():
    print(f"🚀 啟動極速資料生產管線 (Hyper-Drive Mode)")
    
    # 1. 確保 Bridge 資料夾存在
    for d in ['bridge_tx', 'bridge_tx_remote', 'bridge']:
        os.makedirs(d, exist_ok=True)

    # 2. 智慧修改 config.py (強制 RSI_SCALE = 3150000.0 與打開硬體瑕疵)
    cfg_path = Path('config.py')
    cfg_orig = cfg_path.read_text()
    cfg_new = re.sub(r'RSI_SCALE\s*=\s*[\d.]+', f'RSI_SCALE = {RSI_SCALE}', cfg_orig)
    cfg_new = re.sub(r'AUX_DISABLE_IQPA\s*=\s*(True|False)', 'AUX_DISABLE_IQPA = False', cfg_new)
    cfg_path.write_text(cfg_new)

    try:
        # 🌟 核心加速：模型只載入一次！
        print("🧠 正在載入 NTSCC 預訓練模型到 GPU (只載入一次)...")
        # ✅ 已修正: 使用正確的 ntscc_ckpt 參數
        tx_model = SemanticTX(ntscc_ckpt=NTSCC_CKPT, normalize_power=True)

        for split in ['train', 'val']:
            local_imgs = sorted(glob.glob(os.path.join(ROOT_DIR, split, "local", "*.png")))
            remote_imgs = sorted(glob.glob(os.path.join(ROOT_DIR, split, "remote", "*.png")))
            pairs = list(zip(local_imgs, remote_imgs))
            
            if not pairs:
                print(f"⚠️ 找不到 {split} 圖片，跳過。")
                continue

            dataset = []
            print(f"\n⚡ 開始極速處理 {split} 資料集 ({len(pairs)} 筆)...")
            
            error_count = 0
            for loc_path, rem_path in tqdm(pairs, desc=f"{split.upper()} Progress"):
                try:
                    # [極速步驟 A] RAM 內推論 Local TX
                    img_loc = load_and_resize(loc_path)
                    # ✅ 已修正: 使用 transmit() 並解包回傳的 dict
                    res_loc = tx_model.transmit(img_loc, cbr=1/16)
                    np.save('bridge_tx/x_tx.npy', res_loc['x_tx'])
                    with open('bridge_tx/meta_tx.json', 'w') as f: json.dump(res_loc['meta'], f)

                    # [極速步驟 B] RAM 內推論 Remote TX
                    img_rem = load_and_resize(rem_path)
                    # ✅ 已修正: 使用 transmit() 並解包回傳的 dict
                    res_rem = tx_model.transmit(img_rem, cbr=1/16)
                    np.save('bridge_tx_remote/x_tx.npy', res_rem['x_tx'])
                    with open('bridge_tx_remote/meta_tx.json', 'w') as f: json.dump(res_rem['meta'], f)

                    # [極速步驟 C] 純呼叫類比物理通道 (省去 RX 推論與各種 Subprocess 開銷)
                    res = subprocess.run("python run_analog_semantic.py", shell=True, capture_output=True, text=True)
                    if res.returncode != 0:
                        error_count += 1
                        continue

                    # [極速步驟 D] 打包 Tensor
                    x_target_np = np.load('bridge_tx_remote/x_tx.npy')
                    x_cond_np = np.load('bridge_tx/x_tx.npy')
                    y_noisy_np = np.load('bridge/y_adc.npy')

                    scale = np.std(y_noisy_np) + 1e-8
                    dataset.append({
                        'target': process_complex_to_1d(x_target_np / scale),
                        'cond': process_complex_to_1d(x_cond_np / scale),
                        'noisy': process_complex_to_1d(y_noisy_np / scale)
                    })

                except Exception as e:
                    error_count += 1
                    pass

            if dataset:
                out_name = f"sdd_diffusion_dataset_{split}.pt"
                torch.save(dataset, out_name)
                print(f"✅ {split} 處理完畢！成功儲存 {len(dataset)} 筆至 {out_name} (失敗: {error_count})")

    finally:
        # 無論如何都會把 config.py 復原
        cfg_path.write_text(cfg_orig)
        print("\n🧹 已將 config.py 復原至初始狀態。")

if __name__ == "__main__":
    main()