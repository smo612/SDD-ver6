"""
run_tx_kodak_batch.py - 批量處理 Kodak 圖片（添加歸一化控制與自訂路徑支援）
"""
import numpy as np
from PIL import Image
from pathlib import Path
import sys
import argparse
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipelines.tx_semantic import SemanticTX

# NTSCC Checkpoint 路徑（全域設定）
NTSCC_CKPT = "checkpoints/PSNR_SNR=10_gaussian/ntscc_hyperprior_quality_4_psnr.pth"

def load_kodak_image(img_name: str, kodak_dir: str = 'data/kodak', target_size=(128, 128)):
    """載入並前處理影像 (支援自訂路徑與 Kodak 預設路徑)"""
    
    # 🌟 智慧判斷：如果傳入的已經是一個存在的完整路徑，就直接用它
    if Path(img_name).exists():
        img_path = Path(img_name)
    else:
        # 原本的 Kodak 邏輯
        if not img_name.endswith('.png'):
            img_name = f"{img_name}.png"
        img_path = Path(kodak_dir) / img_name
    
    if not img_path.exists():
        raise FileNotFoundError(f"找不到影像: {img_path}")
    
    img = Image.open(img_path).convert('RGB')
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    img_np = np.array(img).astype(np.float32) / 255.0
    
    print(f"[Load Image] {img_path}")
    print(f"  Shape: {img_np.shape}, Range: [{img_np.min():.3f}, {img_np.max():.3f}]")
    
    return img_np, str(img_path)

def process_single_image(img_name: str, 
                         ckpt_path: str, 
                         output_dir: str = 'bridge_tx', 
                         cbr: float = 1/16,
                         normalize_power: bool = True):
    print("=" * 60)
    print(f"處理影像: {img_name}")
    if not normalize_power:
        print("⚠️  測試模式：功率歸一化已禁用")
    print("=" * 60)
    
    img, img_path = load_kodak_image(img_name)
    
    print("\n建立 TX 管線（Real NTSCC Encoder）...")
    tx = SemanticTX(
        ntscc_ckpt=ckpt_path,
        use_pilot=True,
        pilot_period=64,
        normalize_power=normalize_power
    )
    
    print("\n執行 TX 管線...")
    result = tx.transmit(img, cbr=cbr, sps=1)
    
    result['meta']['source_info'] = {
        'source_image': img_path,
        'image_name': img_name,
        'dataset': 'Custom/Kodak',
    }
    
    tx.save_bridge(x_tx=result['x_tx'], meta=result['meta'], output_dir=output_dir)
    
    print(f"\n✓ {img_name} 處理完成！")
    print(f"  輸出: {output_dir}/")
    print(f"    - x_tx.npy:    {len(result['x_tx'])} 個符號")
    return result

def process_all_kodak(ckpt_path: str, output_base: str = 'bridge_tx_kodak', cbr: float = 1/16, normalize_power: bool = True):
    results = {}
    for i in range(1, 25):
        img_name = f"kodim{i:02d}"
        output_dir = f"{output_base}/{img_name}"
        try:
            result = process_single_image(img_name, ckpt_path, output_dir=output_dir, cbr=cbr, normalize_power=normalize_power)
            results[img_name] = {'status': 'success', 'n_symbols': len(result['x_tx']), 'power': float(np.mean(np.abs(result['x_tx'])**2)), 'normalized': normalize_power}
            print("")
        except Exception as e:
            print(f"\n✗ {img_name} 處理失敗: {e}")
            results[img_name] = {'status': 'failed', 'error': str(e)}
            
    summary_path = f"{output_base}/summary.json"
    with open(summary_path, 'w') as f: json.dump(results, f, indent=2)
    print("\n" + "=" * 60)
    print("批量處理完成！")
    success_count = sum(1 for r in results.values() if r['status'] == 'success')
    print(f"  成功: {success_count} / {len(results)}")

def main():
    parser = argparse.ArgumentParser(description='TX 處理（Real NTSCC）')
    parser.add_argument('--img', type=str, help='指定圖片（名稱或路徑）')
    parser.add_argument('--all', action='store_true', help='處理全部 24 張')
    parser.add_argument('--cbr', type=float, default=1/16)
    parser.add_argument('--output', type=str, default='bridge_tx')
    parser.add_argument('--ckpt', type=str, default=NTSCC_CKPT)
    parser.add_argument('--no-normalize', action='store_true')
    args = parser.parse_args()
    
    ckpt_path = args.ckpt
    normalize_power = not args.no_normalize
    
    if not Path(ckpt_path).exists():
        print(f"✗ Checkpoint 不存在: {ckpt_path}")
        sys.exit(1)
        
    if args.all:
        process_all_kodak(ckpt_path, output_base='bridge_tx_kodak', cbr=args.cbr, normalize_power=normalize_power)
    elif args.img:
        process_single_image(args.img, ckpt_path, output_dir=args.output, cbr=args.cbr, normalize_power=normalize_power)
    else:
        process_single_image('kodim01', ckpt_path, output_dir=args.output, cbr=args.cbr, normalize_power=normalize_power)

if __name__ == "__main__":
    main()