#!/usr/bin/env python3
"""
CDiff_multiscale.py - 多尺度版本 Diffusion 訓練腳本

改動說明（對比原版 CDiff.py）：
1. 讀取多尺度資料集（由 fast_diffusion_dataset_multiscale.py 生成）
2. 每個 epoch 都計算 val loss，並存完整 checkpoint（含 epoch/loss/optimizer）
3. 自動追蹤 best val loss，訓練完後可用 pick_best_ckpt.py 選最佳模型

用法：
  python CDiff_multiscale.py

訓練完後用 pick_best_ckpt.py 評估並選最佳 checkpoint。
"""
import os
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from torch import optim
from modules_CDiff import UNet
import logging
import json
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Dataset, DataLoader

logging.basicConfig(
    format="%(asctime)s - %(levelname)s: %(message)s",
    level=logging.INFO, datefmt="%I:%M:%S"
)


class SDDDataset(Dataset):
    def __init__(self, pt_file):
        logging.info(f"載入資料集: {pt_file}")
        self.data = torch.load(pt_file, weights_only=False)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return item['target'], item['cond'], item['noisy']


class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, device="cuda"):
        self.noise_steps = noise_steps
        self.device = device
        self.beta = torch.linspace(beta_start, beta_end, noise_steps).to(device)
        self.alpha = 1 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def add_noise_ddpm(self, x, t):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None]
        sqrt_one_minus = torch.sqrt(1 - self.alpha_hat[t])[:, None, None]
        noise = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus * noise, noise

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=250, size=(n,))


def train(args):
    device = args.device
    os.makedirs(os.path.join("ddpm_models", args.run_name), exist_ok=True)

    train_dataset = SDDDataset("sdd_diffusion_dataset_train.pt")
    val_dataset   = SDDDataset("sdd_diffusion_dataset_val.pt")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    logging.info(f"Train: {len(train_dataset)} 筆  Val: {len(val_dataset)} 筆")

    diffusion = Diffusion(device=device)
    model     = UNet(c_in=6, c_out=2, device=device).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    mse       = nn.MSELoss()
    logger    = SummaryWriter(os.path.join("runs", args.run_name))

    best_val_loss = float('inf')
    best_epoch    = -1
    history       = []

    for epoch in range(args.epochs):
        # ── 訓練 ──
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for target, cond, noisy in pbar:
            target = target.to(device)
            cond   = cond.to(device)
            noisy  = noisy.to(device)

            t = diffusion.sample_timesteps(target.shape[0]).to(device)
            x_t, noise = diffusion.add_noise_ddpm(target, t)
            condition  = torch.cat([noisy, cond], dim=1)
            pred_noise = model(x_t, t, x_hat=condition)

            loss = mse(noise, pred_noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            pbar.set_postfix(MSE=f"{loss.item():.6f}")

        avg_train = float(np.mean(train_losses))
        logger.add_scalar("Loss/train", avg_train, epoch)

        # ── Validation ──
        model.eval()
        val_losses = []
        with torch.no_grad():
            for target, cond, noisy in val_loader:
                target = target.to(device)
                cond   = cond.to(device)
                noisy  = noisy.to(device)
                t = diffusion.sample_timesteps(target.shape[0]).to(device)
                x_t, noise = diffusion.add_noise_ddpm(target, t)
                condition  = torch.cat([noisy, cond], dim=1)
                pred_noise = model(x_t, t, x_hat=condition)
                val_losses.append(mse(noise, pred_noise).item())

        avg_val = float(np.mean(val_losses))
        logger.add_scalar("Loss/val", avg_val, epoch)

        logging.info(f"Epoch {epoch+1:3d}  train={avg_train:.6f}  val={avg_val:.6f}")

        # ── 儲存 checkpoint（每個 epoch 都存完整 state） ──
        ckpt = {
            'epoch':            epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state':  optimizer.state_dict(),
            'train_loss':       avg_train,
            'val_loss':         avg_val,
        }
        # 每 10 epoch 存一個帶 epoch 號的 checkpoint
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            ckpt_path = os.path.join("ddpm_models", args.run_name, f"ckpt_epoch_{epoch}.pt")
            torch.save(ckpt, ckpt_path)
            logging.info(f"  → 存檔: ckpt_epoch_{epoch}.pt")

        # 永遠存一份 best（只存 model_state_dict 即可，給 inference 用）
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_epoch    = epoch
            torch.save(
                model.state_dict(),
                os.path.join("ddpm_models", args.run_name, "ckpt_best.pt")
            )
            logging.info(f"  ★ 新 best val={avg_val:.6f}（epoch {epoch}）")

        history.append({'epoch': epoch, 'train': avg_train, 'val': avg_val})

    # ── 訓練結束，存 history ──
    history_path = os.path.join("ddpm_models", args.run_name, "training_history.json")
    with open(history_path, 'w') as f:
        json.dump({'best_epoch': best_epoch, 'best_val_loss': best_val_loss, 'history': history}, f, indent=2)

    logging.info(f"\n✅ 訓練完成！Best epoch={best_epoch}  val_loss={best_val_loss:.6f}")
    logging.info(f"   最佳模型：ddpm_models/{args.run_name}/ckpt_best.pt")
    logging.info(f"   完整記錄：{history_path}")


def launch():
    import argparse
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    args.run_name  = "SDD_Diffusion_VER6_MultiScale"
    args.epochs    = 200
    args.batch_size = 4
    args.device    = "cuda"
    args.lr        = 3e-4

    train(args)


if __name__ == '__main__':
    launch()