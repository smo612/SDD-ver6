import os
import random
from PIL import Image
from pathlib import Path
from tqdm import tqdm

# ==========================================
# 參數設定區 (務實平衡版: 3000 Train / 300 Val)
# ==========================================
DIV2K_DIR = "/home/ee715-3090/文件/SDD FINAL VER4/DIV2K_train_HR"
OUTPUT_DIR = "data/div2k_robust"

TRAIN_SPLIT = 760  # 750 張作為 Train 原圖池
VAL_SPLIT = 40     # 50 張作為 Val 原圖池
CROP_SIZE = 128

# 🚀 SMOKE TEST 開關 (已為您設為 False，直接執行務實全量生產)
SMOKE_TEST = False

if SMOKE_TEST:
    print("⚠️ 目前為 Smoke Test 模式：僅產生小量數據以驗證 Pipeline")
    NUM_TRAIN_PAIRS = 500
    NUM_VAL_PAIRS = 50
else:
    print("🔥 目前為務實訓練模式：產生 3000 組 Train 與 300 組 Val 的平衡數據")
    NUM_TRAIN_PAIRS = 10000  # 👈 務實調整
    NUM_VAL_PAIRS = 1000     # 👈 務實調整

# 建立目錄結構
DIRS = {
    'train_local': os.path.join(OUTPUT_DIR, "train", "local"),
    'train_remote': os.path.join(OUTPUT_DIR, "train", "remote"),
    'val_local': os.path.join(OUTPUT_DIR, "val", "local"),
    'val_remote': os.path.join(OUTPUT_DIR, "val", "remote")
}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

def random_crop(img, size=CROP_SIZE):
    w, h = img.size
    if w < size or h < size:
        img = img.resize((max(w, size), max(h, size)), Image.Resampling.LANCZOS)
        w, h = img.size
    left = random.randint(0, w - size)
    top = random.randint(0, h - size)
    return img.crop((left, top, left + size, top + size))

def generate_pairs(image_paths, num_pairs, out_local_dir, out_remote_dir, desc):
    error_count = 0
    for i in tqdm(range(num_pairs), desc=desc):
        loc_path, rem_path = random.sample(image_paths, 2)
        try:
            loc_img = Image.open(loc_path).convert('RGB')
            rem_img = Image.open(rem_path).convert('RGB')
            
            loc_cropped = random_crop(loc_img)
            rem_cropped = random_crop(rem_img)
            
            loc_cropped.save(os.path.join(out_local_dir, f"local_{i:05d}.png"))
            rem_cropped.save(os.path.join(out_remote_dir, f"remote_{i:05d}.png"))
        except Exception as e:
            error_count += 1
            print(f"\n❌ [錯誤] 處理 {loc_path.name} 與 {rem_path.name} 時失敗: {e}")
            
    if error_count > 0:
        print(f"⚠️ {desc} 過程中有 {error_count} 組發生錯誤被跳過。")
    return error_count

def save_split_list(paths, filename):
    """儲存切分清單，確保實驗可重現"""
    filepath = os.path.join(OUTPUT_DIR, filename)
    with open(filepath, 'w') as f:
        for p in paths:
            f.write(f"{p.name}\n")
    print(f"💾 已儲存清單: {filepath}")

def main():
    print(f"🔍 掃描 DIV2K 資料夾: {DIV2K_DIR}")
    valid_exts = {'.png', '.jpg', '.jpeg'}
    img_paths = [p for p in Path(DIV2K_DIR).rglob('*') if p.suffix.lower() in valid_exts]
    
    if len(img_paths) < (TRAIN_SPLIT + VAL_SPLIT):
        print(f"❌ 圖片數量不足 {TRAIN_SPLIT + VAL_SPLIT} 張！找到 {len(img_paths)} 張。")
        return
        
    # 1. 嚴格的 Image-level Split (固定 Seed)
    random.seed(42)
    img_paths_sorted = sorted(img_paths)
    random.shuffle(img_paths_sorted)
    
    train_paths = img_paths_sorted[:TRAIN_SPLIT]
    val_paths = img_paths_sorted[TRAIN_SPLIT:TRAIN_SPLIT+VAL_SPLIT]
    
    print(f"✅ 成功切分: {len(train_paths)} 張 Train, {len(val_paths)} 張 Val")
    
    save_split_list(train_paths, "train_list.txt")
    save_split_list(val_paths, "val_list.txt")
    
    # 2. 產生 Train Pairs
    print(f"\n🚀 開始生成 {NUM_TRAIN_PAIRS} 組 Train 數據...")
    generate_pairs(train_paths, NUM_TRAIN_PAIRS, DIRS['train_local'], DIRS['train_remote'], "Train Pairs")
    
    # 3. 產生 Val Pairs
    print(f"\n🚀 開始生成 {NUM_VAL_PAIRS} 組 Val 數據...")
    generate_pairs(val_paths, NUM_VAL_PAIRS, DIRS['val_local'], DIRS['val_remote'], "Val Pairs")

    print(f"\n🎉 處理完成！資料存於: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()