#!/usr/bin/env python3
"""
run_sdd_final.py - SDD Final Experiment (VER4: AI-SIC Diffusion Integration)

類比模式說明（三選一，互斥）：
  預設（不加任何 flag）  →  Aux-TX realistic analog SIC（你的主系統）
  --toy-analog           →  oracle 50 dB analog SIC（IBFD-SC 2025 paper baseline）
  --old-sdd              →  舊版 realistic analog SIC，no PA nonlinearity
                             （你開發 Aux-TX 之前的 SDD baseline，Ablation Study 用）

修復歷史：
1. 容忍 SINR 為 None（Diffusion 模式）
2. 確保印出 PSNR
3. AUX_DISABLE_IQPA 狀態顯示
4. --aux-disable-iqpa 覆寫 config
5. --use-diffusion：Conditional Diffusion 取代傳統數位 SIC
6. 路徑空白造成解析崩潰
7. 智慧判斷 GT 絕對路徑
8. RX 解碼時另存 bridge_rx/img_original_remote.png
9. --toy-analog：50 dB oracle（IBFD-SC baseline）
10. --old-sdd：舊版 realistic analog，no PA（Ablation baseline）
"""
import os
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import argparse
import subprocess
import shutil
from pathlib import Path
import json
import re
import numpy as np
import sys

sys.path.append(os.getcwd())

try:
    import config
    default_aux_disable = getattr(config, 'AUX_DISABLE_IQPA', 'Unknown')
except ImportError:
    default_aux_disable = 'Unknown'


def run_command(cmd, desc):
    print(f"➜ {desc}...", end=" ", flush=True)
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.returncode != 0:
        print("❌ 失敗")
        print("="*40 + " ERROR LOG " + "="*40)
        print(res.stderr)
        print(res.stdout)
        print("="*90)
        exit(1)
    print("✅")


def force_cleanup(path_str):
    p = Path(path_str)
    if p.exists():
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',  type=str, required=True)
    parser.add_argument('--remote', type=str, required=True)
    parser.add_argument('--backend', type=str, default='mp', choices=['wlls', 'mp'])
    parser.add_argument('--rsi-scale', type=float, default=20.0)
    parser.add_argument('--no-digital-sic', action='store_true')
    parser.add_argument('--no-normalize',   action='store_true')
    parser.add_argument('--use-diffusion',  action='store_true',
                        help="使用 Conditional Diffusion 取代傳統數位 SIC")

    # ── 類比端模式（三選一）──
    analog_group = parser.add_mutually_exclusive_group()
    analog_group.add_argument('--toy-analog', action='store_true',
                              help="oracle 50 dB analog SIC（IBFD-SC 2025 paper baseline）")
    analog_group.add_argument('--old-sdd',    action='store_true',
                              help="舊版 realistic analog SIC，no PA nonlinearity "
                                   "（Aux-TX 之前的 SDD baseline，Ablation Study 用）")

    parser.add_argument('--aux-disable-iqpa', type=str, choices=['True', 'False'], default=None,
                        help="強制覆寫 AUX_DISABLE_IQPA（僅 Aux-TX 模式有效）")
    args = parser.parse_args()

    # ── 類比模式字串 ──
    if args.toy_analog:
        analog_mode_str  = "TOY 50dB oracle (IBFD-SC 2025 baseline)"
        analog_script    = "run_analog_semantic_toy.py"
        analog_desc      = "執行 Toy 類比模擬 (50dB oracle)"
    elif args.old_sdd:
        analog_mode_str  = "Old SDD Realistic (no PA, 23dB target, with saturation)"
        analog_script    = "run_analog_semantic_old_sdd.py"
        analog_desc      = "執行舊版 SDD Realistic Analog SIC (Ablation baseline)"
    else:
        analog_mode_str  = "Aux-TX Realistic (WL+NL FIR)"
        analog_script    = "run_analog_semantic.py"
        analog_desc      = "執行 Aux-TX 類比物理模擬"

    if args.aux_disable_iqpa is not None:
        run_aux_status = True if args.aux_disable_iqpa == 'True' else False
        status_source  = "Argparse 覆寫"
    else:
        run_aux_status = default_aux_disable
        status_source  = "Config 預設"

    print("\n" + "="*60)
    print(f"🚀 SDD Final Physics Simulation (RSI={args.rsi_scale}x)")
    print(f"⚙️  類比模式: {analog_mode_str}")
    if not args.toy_analog and not args.old_sdd:
        print(f"⚙️  硬體設定: AUX_DISABLE_IQPA = {run_aux_status} ({status_source})")
    print(f"🧠 AI-SIC (Diffusion) 啟用狀態: {args.use_diffusion}")
    print("="*60 + "\n")

    # 1. 準備 TX
    norm_flag = "--no-normalize" if args.no_normalize else ""
    run_command(f'python scripts/run_tx_kodak_batch.py --img "{args.local}" {norm_flag}',
                "生成干擾源 (Local TX)")
    force_cleanup('bridge_tx_local')
    shutil.copytree('bridge_tx', 'bridge_tx_local')

    run_command(f'python scripts/run_tx_kodak_batch.py --img "{args.remote}" {norm_flag}',
                "生成期望訊號 (Remote TX)")
    force_cleanup('bridge_tx_remote')
    shutil.move('bridge_tx', 'bridge_tx_remote')

    force_cleanup('bridge_tx')
    shutil.move('bridge_tx_local', 'bridge_tx')

    # 2. 執行類比模擬
    cfg_path = Path('config.py')
    cfg_orig = cfg_path.read_text()
    cfg_new  = re.sub(r'RSI_SCALE\s*=\s*[\d.]+',
                      f'RSI_SCALE = {args.rsi_scale}', cfg_orig)
    # AUX_DISABLE_IQPA 只對 Aux-TX 模式有效
    if args.aux_disable_iqpa is not None and not args.toy_analog and not args.old_sdd:
        cfg_new = re.sub(r'AUX_DISABLE_IQPA\s*=\s*(True|False)',
                         f'AUX_DISABLE_IQPA = {args.aux_disable_iqpa}', cfg_new)
    cfg_path.write_text(cfg_new)
    try:
        run_command(f"python {analog_script}", analog_desc)
    finally:
        cfg_path.write_text(cfg_orig)

    # 3. 數位消除 / Diffusion
    force_cleanup('bridge_digital')
    Path('bridge_digital').mkdir(exist_ok=True)

    if args.use_diffusion:
        run_command("python run_diffusion.py", "執行 Diffusion AI-SIC 去噪精修")
        with open('bridge/meta.json') as f:
            m = json.load(f)
        d_meta = {
            'Digital_supp_note': 'Diffusion AI-SIC',
            'SINR_after_digital': None,
            'backend': 'Diffusion'
        }
        with open('bridge_digital/metrics.json', 'w') as f:
            json.dump(d_meta, f)

    elif args.no_digital_sic:
        print("➜ Digital SIC... (已跳過: Analog Only Mode)")
        shutil.copy('bridge/y_adc.npy', 'bridge_digital/y_clean.npy')
        with open('bridge/meta.json') as f:
            m = json.load(f)
        d_meta = {
            'Digital_supp_note': 'SKIPPED',
            'SINR_after_digital': m['SINR_analog'],
            'backend': 'None'
        }
        with open('bridge_digital/metrics.json', 'w') as f:
            json.dump(d_meta, f)

    else:
        if Path("scripts/run_digital_sic.py").exists():
            run_command(f"python scripts/run_digital_sic.py --backend {args.backend}",
                        f"執行傳統數位消除 ({args.backend.upper()})")
        else:
            print("⚠️ 找不到 scripts/run_digital_sic.py，跳過。")

    # 4. RX 解碼
    rx_script = f"""
import os, sys, warnings
os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.filterwarnings('ignore')
sys.path.append(os.getcwd())

import numpy as np, json
from PIL import Image
from src.semantic.ntscc_rx_wrapper import NTSCCRXWrapper
import logging
logging.getLogger().setLevel(logging.ERROR)

y  = np.load('bridge_digital/y_clean.npy')
with open('bridge/meta_tx_remote.json') as f:
    tx = json.load(f)

remote_str = r"{args.remote}"
if os.path.exists(remote_str):
    gt_path = remote_str
else:
    gt_path = f"data/kodak/{{remote_str}}.png"

from pathlib import Path
Path('bridge_rx').mkdir(exist_ok=True)

img_gt = None
if os.path.exists(gt_path):
    img_gt_pil = Image.open(gt_path).convert('RGB').resize((128, 128), Image.LANCZOS)
    img_gt = np.array(img_gt_pil).astype(np.float32) / 255.0
    img_gt_pil.save('bridge_rx/img_original_remote.png')
else:
    print(f"⚠️ 找不到 GT: {{gt_path}}")

dec = NTSCCRXWrapper(
    ckpt_path="checkpoints/PSNR_SNR=10_gaussian/ntscc_hyperprior_quality_4_psnr.pth",
    device='cuda'
)
img, m = dec.decode(y, original_img=img_gt, img_size=(128, 128), cbr=1/16, meta_tx=tx)

Image.fromarray((img * 255).astype(np.uint8)).save('bridge_rx/img_recon_remote.png')
with open('bridge_rx/metrics_remote.json', 'w') as f:
    json.dump(m, f)
"""
    Path('_rx_tmp.py').write_text(rx_script)
    run_command("python _rx_tmp.py", "執行 NTSCC 語意解碼")
    Path('_rx_tmp.py').unlink()

    # 5. 最終報告
    print("\n" + "="*60)
    print("📊 最終物理實驗報告 (Final Report)")
    print("="*60)
    try:
        with open('bridge/meta.json') as f:            am = json.load(f)
        with open('bridge_digital/metrics.json') as f: dm = json.load(f)
        with open('bridge_rx/metrics_remote.json') as f: rm = json.load(f)

        sinr_pre     = am.get('SINR_pre', 0)
        sinr_ana     = am.get('SINR_analog', 0)
        sinr_fin     = dm.get('SINR_after_digital')
        gain_ana     = sinr_ana - sinr_pre
        backend_name = dm.get('backend', 'None')

        sinr_fin_str = (f"{sinr_fin:6.2f} dB" if sinr_fin is not None
                        else "(Diffusion 隱式去噪，無計算 SINR)")
        total_gain_str = (f"{sinr_fin - sinr_pre:.2f} dB" if sinr_fin is not None
                          else "N/A (直接觀察下方 PSNR)")

        print(f"【實驗配置】")
        print(f"  干擾強度: {am.get('rsi_scale', 0)}x")
        print(f"  類比模式: {analog_mode_str}")
        if not args.toy_analog and not args.old_sdd:
            print(f"  AUX 硬體: {run_aux_status}")
        print(f"  後端去噪: {backend_name.upper()}")
        print(f"\n【SINR 物理演進】")
        print(f"  1. 原始輸入: {sinr_pre:6.2f} dB")
        print(f"  2. 類比消除: {sinr_ana:6.2f} dB  (Gain: {gain_ana:+.2f} dB)")
        print(f"  3. 數位消除: {sinr_fin_str}  [{backend_name}]")
        print(f"\n【最終性能】")
        print(f"  Total SIC: {total_gain_str}")
        psnr_val = rm.get('psnr', -1.0)
        print(f"  PSNR:      {psnr_val:.2f} dB  <-- 關鍵結果！"
              if psnr_val >= 0 else "  PSNR:      N/A")
        if psnr_val > 30.0:
            print(f"\n✅ 實驗成功！高畫質還原 (PSNR > 30dB)")

    except Exception as e:
        print(f"❌ 無法讀取報告: {e}")


if __name__ == '__main__':
    main()