import os
from PIL import Image

def process_photos(input_dir="photo", output_dir="photo_processed", size=(128, 128)):
    # 確保輸出資料夾存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 尋找支援的圖片檔
    valid_exts = ('.jpg', '.jpeg', '.png')
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_exts)]
    
    if not files:
        print(f"⚠️ 在 '{input_dir}' 資料夾中找不到圖片！")
        return

    print(f"🔄 開始處理 {len(files)} 張圖片...")
    for filename in files:
        img_path = os.path.join(input_dir, filename)
        
        try:
            # 確保轉換為標準 RGB (避免帶透明通道的 PNG 造成報錯)
            img = Image.open(img_path).convert('RGB')
            
            # 1. 中心裁切 (Center Crop) - 裁成正方形避免變形
            w, h = img.size
            min_dim = min(w, h)
            left = (w - min_dim) / 2
            top = (h - min_dim) / 2
            right = (w + min_dim) / 2
            bottom = (h + min_dim) / 2
            img_cropped = img.crop((left, top, right, bottom))
            
            # 2. 高品質縮放 (Lanczos)
            img_resized = img_cropped.resize(size, Image.Resampling.LANCZOS)
            
            # 3. 統一存成 PNG 格式
            out_name = os.path.splitext(filename)[0] + ".png"
            out_path = os.path.join(output_dir, out_name)
            img_resized.save(out_path)
            
            print(f"✅ 成功處理: {filename} -> {out_path}")
            
        except Exception as e:
            print(f"❌ 處理 {filename} 時發生錯誤: {e}")

if __name__ == "__main__":
    process_photos()