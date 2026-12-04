
import pandas as pd
import tensorflow as tf
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
IMAGE_DIR = BASE_DIR / "train_images"

# Image settings
IMG_SIZE = 224
BATCH_SIZE = 16
NUM_CLASSES = 5

# Data augmentation for training only
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomTranslation(
        height_factor=0.05,
        width_factor=0.05
    ),
    tf.keras.layers.RandomContrast(0.10)
])


def load_data(csv_file, shuffle=False, augment=False):

    df = pd.read_csv(BASE_DIR / csv_file)

    image_paths = []

    for image_id in df["id_code"]:
        matches = list(IMAGE_DIR.glob(image_id + ".*"))

        if not matches:
            raise FileNotFoundError(
                f"Image not found: {image_id}"
            )

        image_paths.append(str(matches[0]))

    labels = df["diagnosis"].astype("int32").values

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    def process_image(image_path, label):

        image = tf.io.read_file(image_path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(
            image,
            [IMG_SIZE, IMG_SIZE]
        )

        image = tf.cast(image, tf.float32) / 255.0

        return image, label

    dataset = dataset.map(
        process_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if shuffle:
        dataset = dataset.shuffle(1000)

    dataset = dataset.batch(BATCH_SIZE)

    if augment:
        dataset = dataset.map(
            lambda images, labels: (
                data_augmentation(images, training=True),
                labels
            ),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    dataset = dataset.prefetch(1)

    return dataset


# Load datasets
train_ds = load_data(
    "train_split.csv",
    shuffle=True,
    augment=True
)

val_ds = load_data("validation_split.csv")

test_ds = load_data("test_split.csv")


# Verify data
images, labels = next(iter(train_ds))

print("DATA LOADER SUCCESSFUL")
print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Classes:", NUM_CLASSES)
