import os
import numpy as np
from PIL import Image
from pycocotools.coco import COCO


def coco_to_masks(coco_json, image_dir, output_dir):
    """
    Convert COCO JSON annotations to binary PNG mask images.
    One mask is produced per image, combining all annotated objects.
    Useful for QC and evaluation against ground-truth masks.

    Args:
        coco_json:  path to COCO-format annotation JSON
        image_dir:  path to corresponding images
        output_dir: folder where mask PNGs will be saved
    """
    os.makedirs(output_dir, exist_ok=True)
    coco = COCO(coco_json)

    for img_id in coco.getImgIds():
        img_info       = coco.loadImgs(img_id)[0]
        height, width  = img_info["height"], img_info["width"]
        ann_ids        = coco.getAnnIds(imgIds=img_id)
        anns           = coco.loadAnns(ann_ids)

        combined_mask = np.zeros((height, width), dtype=np.uint8)
        for ann in anns:
            mask          = coco.annToMask(ann)
            combined_mask = np.maximum(combined_mask, mask)

        mask_img = Image.fromarray((combined_mask * 255).astype(np.uint8))
        out_name = f"{os.path.splitext(img_info['file_name'])[0]}_mask.png"
        out_path = os.path.join(output_dir, out_name)
        mask_img.save(out_path)
        print(f"Saved: {out_path}")

    print("Mask extraction complete.")
