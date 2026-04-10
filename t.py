import torch
ckpt = torch.load("ddpm_models/SDD_Diffusion_VER4_RSI315W_DIV2K_FINAL_OLD/ckpt_epoch_199.pt", 
                  map_location='cpu', weights_only=False)
if isinstance(ckpt, dict):
    for k, v in ckpt.items():
        if k != 'model_state_dict':
            print(f"{k}: {v}")