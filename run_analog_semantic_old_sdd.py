#!/usr/bin/env python3
"""
run_analog_semantic_old_sdd.py - 舊版 SDD Realistic Analog SIC Baseline

對標你在開發 Aux-TX 之前的原始 SDD 系統，用來做 Ablation Study。

與現在的 run_analog_semantic.py (Aux-TX) 的差異：
  - use_realistic_analog_sic = True     → 有飽和機制、有 gain/phase error
  - enable_pa_nonlinearity  = False     → 舊版沒有開 PA 非線性
  - sic_db = SIC_DB_FIXED (23 dB)      → 目標 23 dB，飽和時降為 17 dB
  - 沒有 Aux-TX WL+NL FIR 預補償       → 純量相減

這條線的戰略定位：
  「在真實硬體缺陷存在（gain/phase error、ADC 飽和）的條件下，
   如果沒有 Aux-TX + Diffusion，系統表現有多差。」
"""
import os
import warnings
os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.filterwarnings('ignore')

import numpy as np
import json
from pathlib import Path
import sys
import config as C

# 直接用上傳的舊版 channel model（已複製到專案根目錄）
# 如果你把 sdd_channel_model_v5(before auxtx).py 重命名放進去，
# 改成 from sdd_channel_model_old import simulate_full_receive_signal
# 這裡為了讓舊版邏輯獨立，直接在本檔內實作等效的 simulate 函數
from sdd_channel_model_old import simulate_full_receive_signal

np.random.seed(42)

def load_tx_signal(bridge_tx_dir='bridge_tx'):
    path = Path(bridge_tx_dir)
    x_tx = np.load(path / 'x_tx.npy')
    with open(path / 'meta_tx.json', 'r') as f:
        meta = json.load(f)
    return x_tx, meta


def main():
    SNR_DB    = C.SNR_DB
    SIC_DB    = C.SIC_DB_FIXED   # 23 dB
    RSI_SCALE = C.RSI_SCALE

    x_self,   _           = load_tx_signal('bridge_tx')
    x_remote, meta_remote = load_tx_signal('bridge_tx_remote')

    # 長度對齊
    max_len = max(len(x_self), len(x_remote))
    if len(x_self)   < max_len: x_self   = np.pad(x_self,   (0, max_len - len(x_self)),   'constant')
    if len(x_remote) < max_len: x_remote = np.pad(x_remote, (0, max_len - len(x_remote)), 'constant')

    # ── 舊版 realistic analog SIC，沒有開 PA 非線性 ──
    rx_out = simulate_full_receive_signal(
        x_remote=x_remote,
        x_self=x_self,
        snr_db=SNR_DB,
        rsi_scale=RSI_SCALE,
        sic_db=SIC_DB,
        use_realistic_analog_sic=True,   # 有飽和機制、有 gain/phase error
        enable_pa_nonlinearity=False      # 舊版沒開 PA
    )

    y_main     = rx_out['y_main']
    y_si_after = rx_out['y_rsi_after_analog']
    noise_var  = rx_out['noise_var']
    info       = rx_out['analog_sic_info']

    y_adc = (y_main + y_si_after).astype(np.complex64)

    P_main      = float(np.mean(np.abs(y_main)**2))
    P_si_before = float(np.mean(np.abs(rx_out['y_rsi_before_analog'])**2))
    P_si_after_ = float(np.mean(np.abs(y_si_after)**2))
    Pn          = float(noise_var)

    SINR_pre  = 10 * np.log10(P_main / (P_si_before + Pn + 1e-18))
    SINR_post = 10 * np.log10(P_main / (P_si_after_ + Pn + 1e-18))
    gain      = SINR_post - SINR_pre

    # analog_sic_info 格式相容（舊版用的是 use_realistic_model key）
    supp = info.get('actual_suppression_db', info.get('Supp_analog', gain))

    meta = {
        'snr_db':      float(SNR_DB),
        'rsi_scale':   float(RSI_SCALE),
        'SINR_pre':    float(SINR_pre),
        'SINR_analog': float(SINR_post),
        'Supp_analog': float(gain),
        'noise_var':   float(noise_var),
        'P_main':      float(P_main),
        'amp_scale':   1.0,
        'analog_mode': 'old_sdd_realistic_no_pa',
        'analog_sic_info': {
            'ASIC_L':   'N/A',
            'ASIC_P':   'N/A',
            'ASIC_P_use': 'N/A',
            'actual_suppression_db': float(supp),
            'saturated': bool(info.get('saturated', False)),
        },
    }

    Path('bridge').mkdir(exist_ok=True)
    np.save('bridge/y_adc.npy',              y_adc)
    np.save('bridge/y_si_after_analog.npy',  y_si_after)
    with open('bridge/meta.json',          'w') as f: json.dump(meta, f, indent=2)
    with open('bridge/meta_tx_remote.json','w') as f: json.dump(meta_remote, f, indent=2)

    sat_str = "（已飽和）" if info.get('saturated', False) else ""
    print(f"[old_sdd analog] SINR_pre={SINR_pre:.2f} dB  "
          f"SINR_analog={SINR_post:.2f} dB  "
          f"Supp={gain:.2f} dB{sat_str}")


if __name__ == "__main__":
    main()