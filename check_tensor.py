import torch
import glob
import random

# 👇 記得把這裡換成你實際放 .pt 檔案的資料夾
SEARCH_PATH = "dataset/train/*.pt" 
pt_files = glob.glob(SEARCH_PATH) 

if not pt_files:
    print(f"❌ 錯誤：在 '{SEARCH_PATH}' 找不到任何 .pt 檔案！請檢查路徑或確認資料已生成。")
else:
    sample_file = random.choice(pt_files)
    print(f"✅ 找到 {len(pt_files)} 個檔案，正在檢查: {sample_file}")
    
    data = torch.load(sample_file)
    for key in ["noisy", "cond", "target"]:
        if key in data:
            tensor = data[key]
            print(f"\n--- {key} ---")
            print(f"Shape: {tensor.shape}")
            print(f"Contains NaN? {torch.isnan(tensor).any().item()}")
            print(f"Contains Inf? {torch.isinf(tensor).any().item()}")
            print(f"Max value: {tensor.max().item():.4f}")
            print(f"Min value: {tensor.min().item():.4f}")
        else:
            print(f"\n--- 警告: 檔案中沒有找到鍵值 '{key}' ---")