
import os
import numpy as np
from PIL import Image

BASE = "IDRiD_dataset/2. All Segmentation Groundtruths/a. Training Set"

folders = {
    "Microaneurysms (MA)": "1. Microaneurysms",
    "Haemorrhages (HE)": "2. Haemorrhages",
    "Hard Exudates (EX)": "3. Hard Exudates"
}

for name, folder in folders.items():

    path = os.path.join(BASE, folder)
    files = sorted(f for f in os.listdir(path) if f.endswith(".tif"))

    mask = np.array(Image.open(os.path.join(path, files[0])))

    print("\n==========", name, "==========")
    print("Sample file:", files[0])
    print("Shape:", mask.shape)
    print("Unique values:", np.unique(mask))
    print("Positive pixels:", np.count_nonzero(mask))
