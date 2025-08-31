import os
import shutil
import random
from tqdm import tqdm

def split_dataset(base_dir="data/PlantVillage", output_dir="data", split_ratio=0.2):
    train_dir = os.path.join(output_dir, "train")
    val_dir = os.path.join(output_dir, "val")

    # Create directories if not exist
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    for class_name in os.listdir(base_dir):
        class_path = os.path.join(base_dir, class_name)
        if not os.path.isdir(class_path):
            continue  # Skip files

        images = [img for img in os.listdir(class_path)
                  if os.path.isfile(os.path.join(class_path, img))]

        random.shuffle(images)
        split_idx = int(len(images) * (1 - split_ratio))
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]

        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

        for img in tqdm(train_imgs, desc=f"Train {class_name}"):
            src = os.path.join(class_path, img)
            dst = os.path.join(train_dir, class_name, img)
            if os.path.isfile(src):
                shutil.copy(src, dst)
                

        for img in tqdm(val_imgs, desc=f"Val {class_name}"):
            src = os.path.join(class_path, img)
            dst = os.path.join(val_dir, class_name, img)
            if os.path.isfile(src):
                shutil.copy(src, dst)

if __name__ == "__main__":
    split_dataset()
