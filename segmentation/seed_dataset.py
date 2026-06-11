import os
import json
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset


class CocoSeedDataset(Dataset):
    def __init__(self, img_dir, ann_file, transforms=None):
        self.img_dir = img_dir
        self.transforms = transforms

        with open(ann_file) as f:
            self.coco = json.load(f)

        self.imgs = {img["id"]: img for img in self.coco["images"]}
        self.anns = {}
        for ann in self.coco["annotations"]:
            img_id = ann["image_id"]
            if img_id not in self.anns:
                self.anns[img_id] = []
            self.anns[img_id].append(ann)

        self.ids = list(self.imgs.keys())

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id   = self.ids[idx]
        img_info = self.imgs[img_id]
        path     = os.path.join(self.img_dir, img_info["file_name"])
        img      = np.array(Image.open(path).convert("RGB"))

        anns = self.anns.get(img_id, [])
        masks, boxes, labels = [], [], []

        for ann in anns:
            segm = ann["segmentation"]
            if isinstance(segm, list):
                mask = np.zeros((img_info["height"], img_info["width"]), dtype=np.uint8)
                for polygon in segm:
                    pts     = np.array(polygon).reshape(-1, 2)
                    pil_mask = Image.fromarray(mask)
                    ImageDraw.Draw(pil_mask).polygon(
                        [tuple(p) for p in pts], outline=1, fill=1
                    )
                    mask = np.array(pil_mask)
                masks.append(mask)
            else:
                raise NotImplementedError("RLE segmentation is not supported")

            bbox = ann["bbox"]
            boxes.append([bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]])
            labels.append(1)

        if masks:
            masks  = torch.as_tensor(np.stack(masks), dtype=torch.uint8)
            boxes  = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            masks  = torch.zeros((0, img.shape[0], img.shape[1]), dtype=torch.uint8)
            boxes  = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes":    boxes,
            "labels":   labels,
            "masks":    masks,
            "image_id": torch.tensor([img_id]),
        }

        if self.transforms:
            img, target = self.transforms(img, target)

        img = torch.as_tensor(img / 255.0, dtype=torch.float32).permute(2, 0, 1)
        return img, target
