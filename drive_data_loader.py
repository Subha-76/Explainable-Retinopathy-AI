
from pathlib import Path
import cv2
import numpy as np

BASE_DIR = Path(__file__).parent / "DRIVE_dataset"

IMAGE_DIR = BASE_DIR / "training" / "images"
VESSEL_DIR = BASE_DIR / "training" / "1st_manual"
MASK_DIR = BASE_DIR / "training" / "mask"

IMG_SIZE = 512

def load_drive_data():
    images = sorted(IMAGE_DIR.glob("*"))
    vessel_files = sorted(VESSEL_DIR.glob("*"))
    mask_files = sorted(MASK_DIR.glob("*"))

    X, Y = [], []

    for image_path, vessel_path, mask_path in zip(
        images, vessel_files, mask_files
    ):
        image = cv2.imread(str(image_path))
        vessel = cv2.imread(str(vessel_path), cv2.IMREAD_GRAYSCALE)
        fov = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        # Use the green channel for retinal vessel visibility
        green = image[:, :, 1]

        green = cv2.resize(green, (IMG_SIZE, IMG_SIZE))
        vessel = cv2.resize(
            vessel, (IMG_SIZE, IMG_SIZE),
            interpolation=cv2.INTER_NEAREST
        )
        fov = cv2.resize(
            fov, (IMG_SIZE, IMG_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        green = green.astype("float32") / 255.0
        vessel = (vessel > 127).astype("float32")
        fov = (fov > 127).astype("float32")

        # Ignore pixels outside the retinal field of view
        vessel = vessel * fov

        X.append(green[..., np.newaxis])
        Y.append(vessel[..., np.newaxis])

    return np.array(X), np.array(Y)


if __name__ == "__main__":
    X, Y = load_drive_data()

    print("Images shape:", X.shape)
    print("Vessel masks shape:", Y.shape)
    print("Image range:", X.min(), "to", X.max())
    print("Mask values:", np.unique(Y))
    print("DRIVE data loading successful!")
