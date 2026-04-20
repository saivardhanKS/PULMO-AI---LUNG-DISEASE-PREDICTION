import os
import shutil
import random

base_dir = r"D:\pulmoAI dataset"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

classes = ['Normal', 'Pneumonia', 'Tuberculosis', 'foreign object']

for cls in classes:
    cls_dir = os.path.join(base_dir, cls)
    if not os.path.isdir(cls_dir):
        continue
        
    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)
    
    files = os.listdir(cls_dir)
    random.shuffle(files)
    
    split_idx = int(0.8 * len(files))
    train_files = files[:split_idx]
    val_files = files[split_idx:]
    
    for f in train_files:
        shutil.move(os.path.join(cls_dir, f), os.path.join(train_dir, cls, f))
    for f in val_files:
        shutil.move(os.path.join(cls_dir, f), os.path.join(val_dir, cls, f))
        
    try:
        os.rmdir(cls_dir)
    except OSError:
        pass # Directory not empty?

print("Dataset successfully split into train and val directories.")
