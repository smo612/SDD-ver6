#!/usr/bin/env python3
"""
pick_best_ckpt.py - 訓練後挑選最佳 checkpoint

用法：
  python pick_best_ckpt.py --run-name SDD_Diffusion_VER5_MultiScale

功能：
1. 讀取 training_history.json，畫出 train/val loss 曲線
2. 找出 val loss 最低的 epoch
3. 列出所有存檔的 checkpoint 供手動選擇
4. 建議最終使用哪個 checkpoint

判斷邏輯：
- 優先選 val loss 最低的 epoch（ckpt_best.pt 已自動存好）
- 若 best epoch 過晚（epoch > 180）可能 overfit，往前找 5% val loss 內的最早 epoch
- 若 train/val loss 差距過大，也提示可能 overfit
"""
import os
import json
import argparse
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def load_history(run_name):
    path = os.path.join("ddpm_models", run_name, "training_history.json")
    if not os.path.exists(path):
        print(f"❌ 找不到 {path}")
        print("   請確認 run_name 正確，或訓練是否已完成。")
        return None
    with open(path) as f:
        return json.load(f)


def list_checkpoints(run_name):
    folder = os.path.join("ddpm_models", run_name)
    ckpts = sorted([
        f for f in os.listdir(folder)
        if f.startswith("ckpt_epoch_") and f.endswith(".pt")
    ])
    return ckpts


def analyze(history_data, run_name):
    history    = history_data['history']
    best_epoch = history_data['best_epoch']
    best_val   = history_data['best_val_loss']

    epochs     = [h['epoch']  for h in history]
    train_loss = [h['train']  for h in history]
    val_loss   = [h['val']    for h in history]

    print("=" * 60)
    print(f"Run: {run_name}")
    print(f"Total epochs: {len(epochs)}")
    print(f"Best val loss: {best_val:.6f}  @ epoch {best_epoch}")
    print("=" * 60)

    # 計算 overfit 程度
    last_10_train = np.mean(train_loss[-10:])
    last_10_val   = np.mean(val_loss[-10:])
    gap = last_10_val - last_10_train
    print(f"\nLast 10 epochs avg  train={last_10_train:.6f}  val={last_10_val:.6f}  gap={gap:.6f}")
    if gap > 0.01:
        print("  ⚠️  train/val 差距偏大，可能有 overfit，建議選較早的 epoch")
    else:
        print("  ✅ train/val 差距正常")

    # 找「5% 容忍度內最早的 epoch」
    threshold = best_val * 1.05
    early_candidates = [h for h in history if h['val'] <= threshold]
    earliest_good = early_candidates[0] if early_candidates else history[best_epoch]
    print(f"\n5% 容忍度閾值: {threshold:.6f}")
    print(f"最早達到此水準的 epoch: {earliest_good['epoch']}  val={earliest_good['val']:.6f}")

    # 最終建議
    print("\n" + "=" * 60)
    print("📋 建議使用的 checkpoint：")
    if abs(earliest_good['epoch'] - best_epoch) <= 20:
        print(f"  → ckpt_best.pt（epoch {best_epoch}，val={best_val:.6f}）")
        print(f"     路徑：ddpm_models/{run_name}/ckpt_best.pt")
    else:
        print(f"  → epoch {earliest_good['epoch']}（val={earliest_good['val']:.6f}，比 best 早 {best_epoch - earliest_good['epoch']} epoch）")
        nearby = [f"ckpt_epoch_{e}.pt" for e in range(
            max(0, earliest_good['epoch']-10),
            min(earliest_good['epoch']+10, len(history))
        ) if os.path.exists(os.path.join("ddpm_models", run_name, f"ckpt_epoch_{e}.pt"))]
        if nearby:
            print(f"     可用的附近 checkpoint：{nearby}")
        print(f"     或直接用：ckpt_best.pt（epoch {best_epoch}）")
    print("=" * 60)

    # 列出所有存檔
    ckpts = list_checkpoints(run_name)
    print(f"\n現有 checkpoint 檔案（{len(ckpts)} 個）：")
    for c in ckpts:
        print(f"  {c}")

    # 畫圖
    if HAS_MPL:
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, train_loss, label='Train loss', color='blue', linewidth=1.5)
        plt.plot(epochs, val_loss,   label='Val loss',   color='orange', linewidth=1.5)
        plt.axvline(x=best_epoch, color='red', linestyle='--', linewidth=1.2, label=f'Best epoch ({best_epoch})')
        plt.axvline(x=earliest_good['epoch'], color='green', linestyle=':', linewidth=1.2,
                    label=f'Earliest good ({earliest_good["epoch"]})')
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.title(f"Training Curve - {run_name}")
        plt.legend()
        plt.grid(True, alpha=0.4)
        plt.tight_layout()
        out_path = os.path.join("ddpm_models", run_name, "training_curve.png")
        plt.savefig(out_path, dpi=150)
        print(f"\n📈 訓練曲線已存至：{out_path}")
    else:
        print("\n（matplotlib 未安裝，跳過畫圖）")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', type=str,
                        default="SDD_Diffusion_VER5_MultiScale",
                        help="訓練時的 run_name（對應 ddpm_models/ 下的資料夾名稱）")
    args = parser.parse_args()

    data = load_history(args.run_name)
    if data is None:
        return

    analyze(data, args.run_name)


if __name__ == '__main__':
    main()