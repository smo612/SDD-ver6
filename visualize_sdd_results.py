#!/usr/bin/env python3
"""
SDD Results Professional Visualization Script (修復版 v3)

✅ 自動讀取 bridge_rx/img_original_remote.png 作為原圖
   （由 run_sdd_final.py 在 RX 解碼時一併儲存，無需額外 --gt）
✅ SINR key 對齊 run_sdd_final.py 實際寫入的 SINR_after_digital
✅ Diffusion / Analog-only 模式不崩潰

Usage:
    python visualize_sdd_results.py --output result.png
    python visualize_sdd_results.py --output result.png --dpi 300
    python visualize_sdd_results.py --output result.png --compact
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import json
from pathlib import Path
from PIL import Image
import argparse


# ============================================================
# 安全格式化
# ============================================================
def safe_format(value, format_spec='.2f', unit='', na_text='N/A'):
    if value is None or value == 'N/A':
        return na_text + (f' {unit}' if unit else '')
    if isinstance(value, (int, float)):
        try:
            return f"{value:{format_spec}}" + (f' {unit}' if unit else '')
        except Exception:
            return na_text + (f' {unit}' if unit else '')
    return str(value) + (f' {unit}' if unit else '')


# ============================================================
# 載入結果
# ============================================================
def load_results(bridge_rx='bridge_rx', bridge_digital='bridge_digital',
                 bridge_analog='bridge'):
    """
    載入所有結果。

    原圖讀取優先順序：
      1. bridge_rx/img_original_remote.png  (run_sdd_final.py 新版自動存)
      2. bridge_rx/comparison_remote.png 左半截  (舊版 fallback)
      3. 都沒有 → img_original = None，畫圖時顯示佔位文字
    """
    results = {}

    # 重建圖
    img_recon_path = Path(bridge_rx) / 'img_recon_remote.png'
    results['img_recon'] = (np.array(Image.open(img_recon_path))
                            if img_recon_path.exists() else None)

    # 原圖
    results['img_original'] = None
    original_path = Path(bridge_rx) / 'img_original_remote.png'
    if original_path.exists():
        img_orig = Image.open(original_path).convert('RGB')
        if results['img_recon'] is not None:
            rh, rw = results['img_recon'].shape[:2]
            if img_orig.size != (rw, rh):
                img_orig = img_orig.resize((rw, rh), Image.Resampling.LANCZOS)
        results['img_original'] = np.array(img_orig)
    else:
        # fallback：從 comparison 切割左半截
        comparison_path = Path(bridge_rx) / 'comparison_remote.png'
        if comparison_path.exists():
            comparison = np.array(Image.open(comparison_path))
            h, w = comparison.shape[:2]
            results['img_original'] = comparison[:, :w // 2]

    # Metrics
    with open(Path(bridge_rx) / 'metrics_remote.json') as f:
        results['rx_metrics'] = json.load(f)
    with open(Path(bridge_digital) / 'metrics.json') as f:
        results['digital_metrics'] = json.load(f)
    with open(Path(bridge_analog) / 'meta.json') as f:
        results['analog_meta'] = json.load(f)

    # 模式判斷
    backend = results['digital_metrics'].get('backend', 'None')
    if backend is None or str(backend) == 'None':
        results['mode'] = 'Analog Only'
        results['has_dsic'] = False
        results['is_diffusion'] = False
    elif str(backend).lower() == 'diffusion':
        results['mode'] = 'AI Assisted (DIFFUSION)'
        results['has_dsic'] = True
        results['is_diffusion'] = True
    else:
        results['mode'] = f'Digital Assisted ({backend.upper()})'
        results['has_dsic'] = True
        results['is_diffusion'] = False

    return results


# ============================================================
# Professional Figure（預設）
# ============================================================
def create_professional_figure(results, output_path='sdd_results_professional.png', dpi=300):
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 10

    fig = plt.figure(figsize=(12, 10), dpi=dpi)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[2, 1, 0.8], hspace=0.35, wspace=0.3)

    mode_name = results['mode']
    if not results['has_dsic']:
        mode_color = 'darkred'
    elif results['is_diffusion']:
        mode_color = '#1a5fb4'
    else:
        mode_color = 'darkgreen'

    # ── Row 0: 圖像對比 ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    if results['img_original'] is not None:
        ax1.imshow(results['img_original'])
        ax1.set_title('Original Image (Remote/Desired)', fontsize=12, fontweight='bold')
    else:
        ax1.text(0.5, 0.5,
                 'Original image not found.\n'
                 'Rerun with updated run_sdd_final.py\n'
                 'to auto-save img_original_remote.png.',
                 ha='center', va='center', fontsize=9, color='gray',
                 transform=ax1.transAxes)
        ax1.set_title('Original Image', fontsize=12, fontweight='bold')
    ax1.axis('off')

    if results['img_recon'] is not None:
        ax2.imshow(results['img_recon'])
        psnr    = results['rx_metrics']['psnr']
        ms_ssim = results['rx_metrics'].get('ms_ssim')
        title   = f'Reconstructed Image\nPSNR: {psnr:.2f} dB'
        if ms_ssim is not None:
            title += f'  |  MS-SSIM: {ms_ssim:.4f}'
        ax2.set_title(title, fontsize=12, fontweight='bold', color=mode_color)
    else:
        ax2.text(0.5, 0.5, 'Reconstruction not found.',
                 ha='center', va='center', transform=ax2.transAxes)
    ax2.axis('off')

    # ── Row 1: SINR Evolution ──
    ax3 = fig.add_subplot(gs[1, :])

    analog_meta  = results['analog_meta']
    digital_meta = results['digital_metrics']

    sinr_pre    = float(analog_meta.get('SINR_pre', 0))
    sinr_analog = float(analog_meta.get('SINR_analog', 0))
    # 相容舊版 key (SINR_digital) 與新版 key (SINR_after_digital)
    sinr_digital = (digital_meta.get('SINR_after_digital')
                    or digital_meta.get('SINR_digital'))
    digital_available = (sinr_digital is not None
                         and sinr_digital != 'N/A'
                         and not results['is_diffusion'])

    if digital_available:
        stages     = ['Before\nAnalog SIC', 'After\nAnalog SIC', 'After\nDigital SIC']
        sinr_vals  = [sinr_pre, sinr_analog, float(sinr_digital)]
        bar_colors = ['#e74c3c', '#f39c12', '#2ecc71']
    else:
        stages     = ['Before\nAnalog SIC', 'After\nAnalog SIC']
        sinr_vals  = [sinr_pre, sinr_analog]
        bar_colors = (['#e74c3c', '#3498db'] if results['is_diffusion']
                      else ['#e74c3c', '#e67e22'])

    x_pos = np.arange(len(stages))
    bars  = ax3.bar(x_pos, sinr_vals, color=bar_colors, alpha=0.82,
                    edgecolor='black', linewidth=1.5, width=0.5)

    y_span = max(abs(v) for v in sinr_vals)
    y_pad  = y_span * 0.18 + 3
    ax3.set_ylim(min(sinr_vals) - y_pad, max(sinr_vals) + y_pad)

    for bar, val in zip(bars, sinr_vals):
        y_txt = bar.get_height() + (y_span * 0.03 + 0.5)
        ax3.text(bar.get_x() + bar.get_width() / 2., y_txt,
                 f'{val:.2f} dB', ha='center', va='bottom',
                 fontsize=10, fontweight='bold')

    if len(sinr_vals) >= 2:
        gain_a = sinr_vals[1] - sinr_vals[0]
        mid_y  = (sinr_vals[0] + sinr_vals[1]) / 2
        ax3.annotate('', xy=(0.5, sinr_vals[1]), xytext=(0.5, sinr_vals[0]),
                     arrowprops=dict(arrowstyle='->', lw=2, color='navy'))
        ax3.text(0.55, mid_y, f'{gain_a:+.1f} dB',
                 ha='left', va='center', fontsize=9, color='navy', fontweight='bold')

    if len(sinr_vals) >= 3:
        gain_d = sinr_vals[2] - sinr_vals[1]
        mid_y2 = (sinr_vals[1] + sinr_vals[2]) / 2
        ax3.annotate('', xy=(1.5, sinr_vals[2]), xytext=(1.5, sinr_vals[1]),
                     arrowprops=dict(arrowstyle='->', lw=2, color='darkgreen'))
        ax3.text(1.55, mid_y2, f'{gain_d:+.1f} dB',
                 ha='left', va='center', fontsize=9, color='darkgreen', fontweight='bold')

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(stages, fontsize=11, fontweight='bold')
    ax3.set_ylabel('SINR (dB)', fontsize=11, fontweight='bold')
    ax3.set_title(f'SINR Evolution  [{mode_name}]', fontsize=12, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    ax3.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.4)

    # ── Row 2: Metrics Table ──
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')

    analog_sic_info = analog_meta.get('analog_sic_info', {})
    analog_supp  = analog_meta.get('Supp_analog')
    digital_supp = digital_meta.get('Digital_supp_si')
    total_supp   = digital_meta.get('Total_supp_SI_only')

    if results['is_diffusion']:
        dsic_str = 'Diffusion (implicit)'
    elif not results['has_dsic']:
        dsic_str = 'Skipped'
    else:
        dsic_str = safe_format(digital_supp, '.2f', 'dB')

    psnr_val  = results['rx_metrics'].get('psnr', 0.0)
    ms_ssim_v = results['rx_metrics'].get('ms_ssim')
    psnr_str  = f"{psnr_val:.2f} dB"
    if ms_ssim_v is not None:
        psnr_str += f"  |  MS-SSIM: {ms_ssim_v:.4f}"

    asic_l = analog_sic_info.get('ASIC_L', '?')
    asic_p = analog_sic_info.get('ASIC_P_use', analog_sic_info.get('ASIC_P', '?'))

    table_data = [
        ['Configuration', '', 'Performance', ''],
        ['Mode', mode_name,
         'Analog Supp.', safe_format(analog_supp, '.2f', 'dB')],
        ['SNR', safe_format(analog_meta.get('snr_db'), '.1f', 'dB'),
         'Digital Supp.', dsic_str],
        ['RSI Scale', f"{analog_meta.get('rsi_scale', 'N/A')}x",
         'Total Supp.', safe_format(total_supp, '.2f', 'dB')],
        ['ASIC L / P', f"L={asic_l}  P={asic_p}",
         'PSNR', psnr_str],
    ]

    table = ax4.table(cellText=table_data, cellLoc='left', loc='center',
                      colWidths=[0.18, 0.32, 0.18, 0.32])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.1)

    for j in range(4):
        c = table[(0, j)]
        c.set_facecolor('#34495e')
        c.set_text_props(weight='bold', color='white')

    for i in range(1, len(table_data)):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')

    psnr_cell = table[(4, 3)]
    if psnr_val >= 30:
        psnr_cell.set_text_props(color='darkgreen', weight='bold')
    elif psnr_val >= 25:
        psnr_cell.set_text_props(color='darkorange', weight='bold')
    else:
        psnr_cell.set_text_props(color='red', weight='bold')

    fig.suptitle('SDD End-to-End System Performance Evaluation',
                 fontsize=16, fontweight='bold', y=0.99)

    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    print(f"✅ 圖表已儲存：{output_path}")
    return fig


# ============================================================
# Compact Figure（論文附圖用）
# ============================================================
def create_compact_figure(results, output_path='sdd_results_compact.png', dpi=300):
    fig = plt.figure(figsize=(15, 5), dpi=dpi)
    gs = GridSpec(1, 3, figure=fig, wspace=0.15)

    ax1 = fig.add_subplot(gs[0, 0])
    if results['img_original'] is not None:
        ax1.imshow(results['img_original'])
        ax1.set_title('Original', fontsize=14, fontweight='bold')
    else:
        ax1.text(0.5, 0.5, 'Original\nnot found',
                 ha='center', va='center', fontsize=11, color='gray',
                 transform=ax1.transAxes)
        ax1.set_title('Original', fontsize=14, fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    if results['img_recon'] is not None:
        ax2.imshow(results['img_recon'])
        psnr = results['rx_metrics']['psnr']
        ax2.set_title(f'Reconstructed\nPSNR: {psnr:.2f} dB',
                      fontsize=14, fontweight='bold')
    else:
        ax2.text(0.5, 0.5, 'Reconstruction\nnot found',
                 ha='center', va='center', transform=ax2.transAxes)
    ax2.axis('off')

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis('off')

    analog_meta  = results['analog_meta']
    digital_meta = results['digital_metrics']

    sinr_pre     = float(analog_meta.get('SINR_pre', 0))
    sinr_analog  = float(analog_meta.get('SINR_analog', 0))
    sinr_digital = (digital_meta.get('SINR_after_digital')
                    or digital_meta.get('SINR_digital'))
    analog_supp  = analog_meta.get('Supp_analog', 0)
    digital_supp = digital_meta.get('Digital_supp_si')
    total_supp   = digital_meta.get('Total_supp_SI_only')
    ms_ssim      = results['rx_metrics'].get('ms_ssim') or 0

    sinr_digital_str = ('Diffusion (implicit)' if results['is_diffusion']
                        else safe_format(sinr_digital, '.2f', 'dB'))
    digital_supp_str = ('Diffusion (implicit)' if results['is_diffusion']
                        else safe_format(digital_supp, '.2f', 'dB'))

    info_text = (
        f"Mode: {results['mode']}\n"
        f"────────────────────\n"
        f"SNR:         {analog_meta.get('snr_db', 'N/A')} dB\n"
        f"RSI Scale:   {analog_meta.get('rsi_scale', 'N/A')}x\n"
        f"\nSINR Evolution\n"
        f"────────────────────\n"
        f"Before:      {sinr_pre:.2f} dB\n"
        f"Analog SIC:  {sinr_analog:.2f} dB\n"
        f"Digital SIC: {sinr_digital_str}\n"
        f"\nSuppression\n"
        f"────────────────────\n"
        f"Analog:      {analog_supp:.2f} dB\n"
        f"Digital:     {digital_supp_str}\n"
        f"Total:       {safe_format(total_supp, '.2f', 'dB')}\n"
        f"\nImage Quality\n"
        f"────────────────────\n"
        f"PSNR:        {results['rx_metrics']['psnr']:.2f} dB\n"
        f"MS-SSIM:     {ms_ssim:.4f}"
    )

    ax3.text(0.05, 0.97, info_text, transform=ax3.transAxes,
             fontsize=9.5, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    print(f"✅ Compact 圖表已儲存：{output_path}")
    return fig


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='SDD Results Visualization (修復版 v3)',
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--bridge-rx',      type=str, default='bridge_rx',
                        help='RX 輸出目錄（預設 bridge_rx）')
    parser.add_argument('--bridge-digital', type=str, default='bridge_digital',
                        help='Digital SIC 輸出目錄（預設 bridge_digital）')
    parser.add_argument('--bridge-analog',  type=str, default='bridge',
                        help='Analog 輸出目錄（預設 bridge）')
    parser.add_argument('--output', type=str, default='sdd_results_professional.png',
                        help='輸出圖片路徑（預設 sdd_results_professional.png）')
    parser.add_argument('--dpi',     type=int,  default=300,
                        help='圖片 DPI（預設 300）')
    parser.add_argument('--compact', action='store_true',
                        help='輸出 compact 版本（1 row，適合論文附圖）')
    args = parser.parse_args()

    print("=" * 60)
    print("SDD Results Visualization (修復版 v3)")
    print("=" * 60)

    try:
        results = load_results(
            bridge_rx=args.bridge_rx,
            bridge_digital=args.bridge_digital,
            bridge_analog=args.bridge_analog,
        )
    except FileNotFoundError as e:
        print(f"❌ 找不到必要檔案：{e}")
        print("請確認已執行完整 run_sdd_final.py 流程")
        return
    except Exception as e:
        print(f"❌ 載入失敗：{e}")
        import traceback
        traceback.print_exc()
        return

    print(f"模式：{results['mode']}")
    print(f"PSNR：{results['rx_metrics']['psnr']:.2f} dB")
    if results['img_original'] is not None:
        print("✅ 原圖載入成功（bridge_rx/img_original_remote.png）")
    else:
        print("⚠️  原圖未找到，左側欄位顯示佔位文字")
        print("   → 使用新版 run_sdd_final.py 重跑即可自動存原圖")

    try:
        if args.compact:
            create_compact_figure(results, args.output, args.dpi)
        else:
            create_professional_figure(results, args.output, args.dpi)
    except Exception as e:
        print(f"❌ 繪圖失敗：{e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()