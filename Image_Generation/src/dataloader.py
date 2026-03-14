import os
import torch
import numpy as np
from PIL import Image as Image
from torchvision.transforms import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

def train_dataloader(path, batch_size=16, num_workers=0, use_transform=True):
    transform = None
    if use_transform:
        img_transform = [
            transforms.ToTensor(),  # 0~1
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5]),  # -1~1
            ]
        img_transform = transforms.Compose(img_transform)

    dataloader = DataLoader(
        MNISTDataset(path, transform=img_transform),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    return dataloader

class MNISTDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.image_list = os.listdir(image_dir)
        self._check_image(self.image_list)
        self.image_list.sort()
        self.transform = transform

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image = Image.open(os.path.join(self.image_dir, self.image_list[idx]))

        if self.transform:
            image = self.transform(image)
        else:
            image = F.to_tensor(image)
        return image

    def _check_image(self, lst):
        for x in lst:
            splits = x.split('.')
            if splits[-1] not in ['png', 'jpg', 'jpeg']:
                raise ValueError

if __name__ == "__main__":
    # test dataloader
    image_path = "mnist"

    loader = train_dataloader(
        path=image_path,
        batch_size=16,
        num_workers=0,
        use_transform=True
    )

    for images in loader:
        print(f"Batch shape: {images.shape}")
        print(f"Value range: {images.min().item()} to {images.max().item()}")
        break