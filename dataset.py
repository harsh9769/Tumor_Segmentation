import os
import cv2
import torch
import numpy as np
from glob import glob
from torch.utils.data import Dataset
import albumentations as A

IMG_SIZE = 256

class MRIDataset(Dataset):
    def __init__(self, root_dir, train=True):
        self.images = []
        for tumor_type in os.listdir(root_dir):
            folder = os.path.join(root_dir, tumor_type)
            imgs = glob(os.path.join(folder, "*.png"))
            for img in imgs:
                if "_mask" not in img:
                    mask = img.replace(".png", "_mask.png")
                    if os.path.exists(mask):
                        self.images.append((img, mask))

        self.transform = A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.Normalize()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path, mask_path = self.images[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, 0)

        augmented = self.transform(image=image, mask=mask)
        image = augmented["image"]
        mask = augmented["mask"] / 255.0

        image = torch.tensor(image).permute(2,0,1).float()
        mask = torch.tensor(mask).unsqueeze(0).float()

        return image, mask
