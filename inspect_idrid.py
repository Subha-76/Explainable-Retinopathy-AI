
import os
from PIL import Image

BASE = "IDRiD_dataset"

folders = {
    "Training": os.path.join(BASE, "1. Original Images", "a. Training Set"),
    "Testing": os.path.join(BASE, "1. Original Images", "b. Testing Set")
}

mask_base = os.path.join(BASE, "2. All Segmentation Groundtruths")

lesions = ["Microaneurysms", "Haemorrhages", "Hard Exudates",
           "Soft Exudates", "Optic Disc"]

for split, image_folder in folders.items():
    print(f"\n===== {split} SET =====")

    images = sorted(
        f for f in os.listdir(image_folder)
        if f.lower().endswith((".jpg", ".png"))
    )

    print("Total original images:", len(images))

    for lesion in lesions:
        mask_folder = os.path.join(
            mask_base,
            "a. Training Set" if split == "Training" else "b. Testing Set",
            next(
                d for d in os.listdir(
                    os.path.join(
                        mask_base,
                        "a. Training Set" if split == "Training" else "b. Testing Set"
                    )
                )
                if lesion.lower() in d.lower()
            )
        )

        masks = [
            f for f in os.listdir(mask_folder)
            if f.lower().endswith(".tif")
        ]

        print(f"\n{lesion}: {len(masks)} masks")

        if images:
            image_path = os.path.join(image_folder, images[0])
            image_size = Image.open(image_path).size
            print("Example image size:", image_size)

        if masks:
            mask_path = os.path.join(mask_folder, masks[0])
            mask_size = Image.open(mask_path).size
            print("Example mask size:", mask_size)
