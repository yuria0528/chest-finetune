import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

VALID_EXT = (".jpg", ".jpeg", ".png")

class PneumoniaDataset(Dataset):
    def __init__(self, data_dir: str, split: str, transform=None):
        """
        data_dir/
          train/NORMAL/*.jpg
          train/PNEUMONIA/*.jpg
          val/...
        """
        self.root = os.path.join(data_dir, split)
        self.transform = transform
        self.classes = ["NORMAL", "PNEUMONIA"]  # 0, 1
        self.samples = []

        for label, cls in enumerate(self.classes):
            cls_dir = os.path.join(self.root, cls)
            if not os.path.isdir(cls_dir):
                raise FileNotFoundError(f"Missing dir: {cls_dir}")
            for fn in os.listdir(cls_dir):
                if not fn.lower().endswith(VALID_EXT):
                    continue
                self.samples.append((os.path.join(cls_dir, fn), label))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

def get_transforms(img_size: int):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(5),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return train_tf, val_tf