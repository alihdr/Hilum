import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class HilumDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transforms=None):
        self.img_dir    = img_dir
        self.mask_dir   = mask_dir
        self.transforms = transforms

        imgs   = sorted(os.listdir(img_dir))
        masks  = sorted(os.listdir(mask_dir))
        common = sorted(set(imgs).intersection(set(masks)))
        self.imgs  = common
        self.masks = common

    def __getitem__(self, idx):
        img_path  = os.path.join(self.img_dir,  self.imgs[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        img  = Image.open(img_path).convert("RGB")
        mask = np.array(Image.open(mask_path).convert("L"))

        obj_ids  = np.unique(mask)[1:]  # drop background (0)
        masks    = mask == obj_ids[:, None, None]
        num_objs = len(obj_ids)

        boxes = []
        for i in range(num_objs):
            pos = np.where(masks[i])
            boxes.append([
                np.min(pos[1]), np.min(pos[0]),
                np.max(pos[1]), np.max(pos[0]),
            ])

        boxes    = torch.as_tensor(boxes, dtype=torch.float32)
        labels   = torch.ones((num_objs,), dtype=torch.int64)
        masks    = torch.as_tensor(masks, dtype=torch.uint8)
        image_id = torch.tensor([idx])
        area     = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        iscrowd  = torch.zeros((num_objs,), dtype=torch.int64)

        target = {
            "boxes":    boxes,
            "labels":   labels,
            "masks":    masks,
            "image_id": image_id,
            "area":     area,
            "iscrowd":  iscrowd,
        }

        if self.transforms is not None:
            img = self.transforms(img)

        return img, target

    def __len__(self):
        return len(self.imgs)


def get_transform(train):
    transforms = [T.ToTensor()]
    if train:
        transforms += [
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.5),
            T.RandomRotation(180),
        ]
    return T.Compose(transforms)
