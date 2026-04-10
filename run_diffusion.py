import os
import json
import torch
import numpy as np
from tqdm import tqdm
from modules_CDiff import UNet
from CDiff import Diffusion
import warnings

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

def process_complex_to_1d(signal, target_len=8704):
    pad_size = target_len - len(signal)
    signal_padded = np.pad(signal, (0, pad_size), mode='constant')
    real_part = np.real(signal_padded)
    imag_part = np.imag(signal_padded)
    tensor_1d = torch.tensor(np.stack([real_part, imag_part]), dtype=torch.float32)
    return tensor_1d.unsqueeze(0)

def process_1d_to_complex(tensor_1d, original_len=8319):
    tensor_1d = tensor_1d.squeeze(0).cpu().numpy()
    complex_signal = tensor_1d[0] + 1j * tensor_1d[1]
    return complex_signal[:original_len]

def get_adaptive_t_start(sinr):
    """
    全段走 Diffusion，無直通。

    sinr >= 14.5 dB    ->  T=2   (輕度干擾，極少步數微修)
    10 <= sinr < 14.5  ->  T=150
    sinr < 10          ->  T=200
    """
    if sinr >= 14.5:
        return 2
    elif sinr >= 10.0:
        return 150
    else:
        return 200

def load_model(model_path, device):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        ep  = ckpt.get('epoch', '?')
        val = ckpt.get('val_loss', float('nan'))
        print(f"  [新版格式] epoch={ep}  val_loss={val:.6f}")
        return ckpt['model_state_dict']
    else:
        print(f"  [舊版格式] 直接讀取 state_dict")
        return ckpt

def main():
    device = "cuda"

    cond_np  = np.load('bridge_tx/x_tx.npy')
    noisy_np = np.load('bridge/y_adc.npy')

    auto_t_start = 200
    try:
        with open('bridge/meta.json', 'r') as f:
            meta = json.load(f)
            sinr_analog = meta.get("SINR_analog", 0)
            auto_t_start = get_adaptive_t_start(sinr_analog)
            print(f"📊 [體檢報告] 前端類比 SINR = {sinr_analog:.2f} dB")
    except Exception:
        print("⚠️ 無法讀取 meta.json，使用預設重症模式 T_start=200")

    T_start = int(os.environ.get("T_START", auto_t_start))
    print(f"🚀 啟動 1D AI-SIC SDEdit (自適應模式: T={T_start}) ...")

    os.makedirs('bridge_digital', exist_ok=True)
    output_path = "bridge_digital/y_clean.npy"

    # 載入模型
    model_path = "ddpm_models/SDD_Diffusion_VER6_MultiScale/ckpt_epoch_199.pt"
    if not os.path.exists(model_path):
        print(f"❌ 找不到模型：{model_path}")
        exit(1)

    print(f"✅ 載入模型：{model_path}")
    model = UNet(c_in=6, c_out=2, device=device).to(device)
    model.load_state_dict(load_model(model_path, device))
    model.eval()
    diffusion = Diffusion(device=device)

    scale     = np.std(noisy_np) + 1e-8
    cond      = process_complex_to_1d(cond_np  / scale).to(device)
    noisy     = process_complex_to_1d(noisy_np / scale).to(device)
    condition = torch.cat([noisy, cond], dim=1)

    t_start_tensor = (torch.ones(1) * T_start).long().to(device)
    alpha_hat_t    = diffusion.alpha_hat[t_start_tensor][:, None, None]
    noise_init     = torch.randn_like(noisy)
    x = torch.sqrt(alpha_hat_t) * noisy + torch.sqrt(1 - alpha_hat_t) * noise_init

    with torch.no_grad():
        for i in tqdm(reversed(range(1, T_start)), total=T_start-1,
                      desc=f"Denoising (T={T_start})", leave=False):
            t = (torch.ones(1) * i).long().to(device)
            predicted_noise = model(x, t, x_hat=condition)

            alpha     = diffusion.alpha[t][:, None, None]
            alpha_hat = diffusion.alpha_hat[t][:, None, None]
            beta      = diffusion.beta[t][:, None, None]

            noise = torch.randn_like(x) if i > 1 else torch.zeros_like(x)
            x = (1 / torch.sqrt(alpha)) * (
                x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise
            ) + torch.sqrt(beta) * noise

    denoised_complex = process_1d_to_complex(x) * scale
    np.save(output_path, denoised_complex)

if __name__ == "__main__":
    main()