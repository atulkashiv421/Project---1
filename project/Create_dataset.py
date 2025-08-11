import os
import random
import shutil
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

# Classes
classes = {
    "ripe": "ripe apple",
    "unripe": "unripe green apple",
    "overripe": "overripe apple"
}

# Create dataset folders
base_dir = "dataset"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

for folder in [train_dir, val_dir]:
    for cls in classes.keys():
        os.makedirs(os.path.join(folder, cls), exist_ok=True)

def download_images(query, limit=50):
    headers = {"User-Agent": "Mozilla/5.0"}
    url = f"https://www.bing.com/images/search?q={query.replace(' ', '+')}&form=HDRSC2"
    
    print(f"\nSearching for: {query}")
    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.text, "html.parser")
    
    img_tags = soup.find_all("img", class_="mimg")
    img_urls = []
    
    for img in img_tags:
        src = img.get("src") or img.get("data-src")
        if src and src.startswith("http"):
            img_urls.append(src)
        if len(img_urls) >= limit:
            break
    
    return img_urls

# Download and save images
for cls, query in classes.items():
    print(f"\nDownloading images for class: {cls}")
    img_urls = download_images(query, limit=60)
    
    cls_download_folder = os.path.join("downloads", cls)
    os.makedirs(cls_download_folder, exist_ok=True)
    
    for i, img_url in enumerate(tqdm(img_urls, desc=f"Downloading {cls}")):
        try:
            img_data = requests.get(img_url, timeout=10).content
            with open(os.path.join(cls_download_folder, f"{cls}_{i}.jpg"), "wb") as f:
                f.write(img_data)
        except:
            pass

# Split into train/val
for cls in classes.keys():
    cls_folder = os.path.join("downloads", cls)
    images = [img for img in os.listdir(cls_folder) if img.endswith(".jpg")]
    
    random.shuffle(images)
    split_idx = int(0.8 * len(images))
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]
    
    for img in train_imgs:
        shutil.copy(os.path.join(cls_folder, img), os.path.join(train_dir, cls))
    for img in val_imgs:
        shutil.copy(os.path.join(cls_folder, img), os.path.join(val_dir, cls))

print("\n✅ Dataset ready!")
print(f"Train folder: {train_dir}")
print(f"Validation folder: {val_dir}")

