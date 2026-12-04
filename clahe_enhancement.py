
import cv2
import pandas as pd
import os
import matplotlib.pyplot as plt

# Dataset location
IMAGE_FOLDER = "train_images"

# Load dataset
df = pd.read_csv("train.csv")

# Select 6 images
samples = df.sample(n=6, random_state=42)

# Create output folder
os.makedirs("enhanced_images", exist_ok=True)

fig, axes = plt.subplots(6, 2, figsize=(10, 22))

for i, (_, row) in enumerate(samples.iterrows()):

    image_id = str(row["id_code"])

    image_path = os.path.join(
        IMAGE_FOLDER, image_id + ".png"
    )

    image = cv2.imread(image_path)

    if image is None:
        print("Image not found:", image_id)
        continue

    # Convert BGR to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Separate LAB channels
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Create CLAHE object
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    # Apply CLAHE to brightness channel
    enhanced_l = clahe.apply(l_channel)

    # Merge channels
    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )

    # Convert back to BGR
    enhanced = cv2.cvtColor(
        enhanced_lab, cv2.COLOR_LAB2BGR
    )

    # Save enhanced image
    output_path = os.path.join(
        "enhanced_images", image_id + "_clahe.png"
    )

    cv2.imwrite(output_path, enhanced)

    # Display original
    axes[i, 0].imshow(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    )

    axes[i, 0].set_title(
        f"Original - Grade {row['diagnosis']}"
    )

    # Display enhanced
    axes[i, 1].imshow(
        cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    )

    axes[i, 1].set_title("CLAHE Enhanced")

    axes[i, 0].axis("off")
    axes[i, 1].axis("off")

plt.tight_layout()

plt.savefig(
    "clahe_comparison.png",
    dpi=300
)

plt.show()

print("CLAHE enhancement completed!")
print("Enhanced images saved in enhanced_images folder.")
