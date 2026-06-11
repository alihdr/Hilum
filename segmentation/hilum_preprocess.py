import os
import cv2
import numpy as np


def apply_masks(mask_dir, img_dir, output_dir):
    """
    Apply binary PNG masks to seed images, replacing the background with white.
    Processes only files whose names begin with 'IMG'.

    Args:
        mask_dir:   folder containing binary mask images
        img_dir:    folder containing the corresponding seed images
        output_dir: folder where masked output images will be saved
    """
    os.makedirs(output_dir, exist_ok=True)

    for mask_file in os.listdir(mask_dir):
        if not mask_file.startswith("IMG"):
            continue
        if not mask_file.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        mask_base = os.path.splitext(mask_file)[0].lower()
        img_found = next(
            (f for f in os.listdir(img_dir)
             if os.path.splitext(f)[0].lower() == mask_base),
            None,
        )
        if img_found is None:
            print(f"No matching image found for {mask_file}")
            continue

        mask  = cv2.imread(os.path.join(mask_dir, mask_file), cv2.IMREAD_GRAYSCALE)
        image = cv2.imread(os.path.join(img_dir, img_found))

        if mask is None or image is None:
            print(f"Error reading {mask_file}")
            continue

        mask            = cv2.resize(mask, (image.shape[1], image.shape[0]))
        _, mask_bin     = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        mask_inv        = cv2.bitwise_not(mask_bin)
        white_bg        = np.full_like(image, 255)
        masked_image    = cv2.bitwise_and(image, image, mask=mask_bin)
        background      = cv2.bitwise_and(white_bg, white_bg, mask=mask_inv)
        final           = cv2.add(masked_image, background)

        out_path = os.path.join(output_dir, f"{mask_base}_whitebg.jpg")
        cv2.imwrite(out_path, final)
        print(f"Saved: {os.path.basename(out_path)}")

    print("Masking complete.")
