
import os
import glob
import cv2
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE = "IDRiD_patches"
SIZE = 512
BATCH_SIZE = 1
EPOCHS = 10

MODEL_PATH = "idrid_lesion_unet_best.keras"

LESIONS = ["MA", "HE", "EX"]

np.random.seed(42)
tf.random.set_seed(42)

print("\n========== IDRiD LESION PIPELINE ==========")

# ==================================================
# 2. FIND TRAINING PATCHES
# ==================================================

train_folder = os.path.join(BASE, "train", "images")

files = sorted(
    glob.glob(os.path.join(train_folder, "*.png"))
)

if not files:
    raise FileNotFoundError("Training patches not found!")

image_ids = sorted(set(
    "_".join(os.path.basename(f).split("_")[:2])
    for f in files
))

train_ids, val_ids = train_test_split(
    image_ids,
    test_size=0.20,
    random_state=42
)

def get_files(ids):
    return sorted([
        f for f in files
        if "_".join(os.path.basename(f).split("_")[:2])
        in ids
    ])

train_files = get_files(train_ids)
val_files = get_files(val_ids)

test_files = sorted(
    glob.glob(os.path.join(BASE, "test", "images", "*.png"))
)

if not test_files:
    raise FileNotFoundError("Test patches not found!")

print("Original training images:", len(train_ids))
print("Original validation images:", len(val_ids))
print("Training patches:", len(train_files))
print("Validation patches:", len(val_files))
print("Testing patches:", len(test_files))

# ==================================================
# 3. LOAD IMAGE AND MASKS
# ==================================================

def load_data(path, split="train"):

    filename = os.path.basename(path)

    image = cv2.imread(path)

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = image.astype("float32") / 255.0

    masks = []

    for lesion in LESIONS:

        mask_path = os.path.join(
            BASE, split, lesion, filename
        )

        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            raise FileNotFoundError(mask_path)

        mask = (mask > 0).astype("float32")

        masks.append(mask)

    mask = np.stack(masks, axis=-1)

    return image, mask

# ==================================================
# 4. BATCH GENERATOR
# ==================================================

def generator(paths, split="train", shuffle=False):

    while True:

        indices = np.arange(len(paths))

        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, len(paths), BATCH_SIZE):

            batch_indices = indices[start:start+BATCH_SIZE]

            images = []
            masks = []

            for index in batch_indices:

                image, mask = load_data(
                    paths[index], split
                )

                images.append(image)
                masks.append(mask)

            yield (
                np.asarray(images, dtype=np.float32),
                np.asarray(masks, dtype=np.float32)
            )

# ==================================================
# 5. BUILD MULTI-OUTPUT U-NET
# ==================================================

def conv_block(x, filters):

    x = tf.keras.layers.Conv2D(
        filters, 3,
        padding="same",
        activation="relu"
    )(x)

    x = tf.keras.layers.Conv2D(
        filters, 3,
        padding="same",
        activation="relu"
    )(x)

    return x


def build_unet():

    inputs = tf.keras.Input(
        shape=(SIZE, SIZE, 3)
    )

    c1 = conv_block(inputs, 8)
    p1 = tf.keras.layers.MaxPooling2D()(c1)

    c2 = conv_block(p1, 16)
    p2 = tf.keras.layers.MaxPooling2D()(c2)

    c3 = conv_block(p2, 32)
    p3 = tf.keras.layers.MaxPooling2D()(c3)

    c4 = conv_block(p3, 64)
    p4 = tf.keras.layers.MaxPooling2D()(c4)

    bridge = conv_block(p4, 128)

    u4 = tf.keras.layers.UpSampling2D()(bridge)
    u4 = tf.keras.layers.Concatenate()([u4, c4])
    c5 = conv_block(u4, 64)

    u3 = tf.keras.layers.UpSampling2D()(c5)
    u3 = tf.keras.layers.Concatenate()([u3, c3])
    c6 = conv_block(u3, 32)

    u2 = tf.keras.layers.UpSampling2D()(c6)
    u2 = tf.keras.layers.Concatenate()([u2, c2])
    c7 = conv_block(u2, 16)

    u1 = tf.keras.layers.UpSampling2D()(c7)
    u1 = tf.keras.layers.Concatenate()([u1, c1])
    c8 = conv_block(u1, 8)

    outputs = tf.keras.layers.Conv2D(
        3, 1,
        activation="sigmoid"
    )(c8)

    return tf.keras.Model(inputs, outputs)

# ==================================================
# 6. DICE + BCE LOSS
# ==================================================

def dice_bce_loss(y_true, y_pred):

    bce = tf.reduce_mean(
        tf.keras.losses.binary_crossentropy(
            y_true, y_pred
        )
    )

    intersection = tf.reduce_sum(
        y_true * y_pred,
        axis=[1, 2]
    )

    denominator = tf.reduce_sum(
        y_true + y_pred,
        axis=[1, 2]
    )

    dice = (
        2.0 * intersection + 1e-6
    ) / (
        denominator + 1e-6
    )

    return bce + (1.0 - tf.reduce_mean(dice))

# ==================================================
# 7. MODEL TRAINING
# ==================================================

print("\n========== MODEL TRAINING ==========")

model = build_unet()

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss=dice_bce_loss
)

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.TerminateOnNaN()
]

history = model.fit(
    generator(train_files, "train", True),
    steps_per_epoch=int(
        np.ceil(len(train_files) / BATCH_SIZE)
    ),
    validation_data=generator(
        val_files, "train", False
    ),
    validation_steps=int(
        np.ceil(len(val_files) / BATCH_SIZE)
    ),
    epochs=EPOCHS,
    callbacks=callbacks
)

print("\nTraining completed!")

# ==================================================
# 8. LOAD BEST MODEL
# ==================================================

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "dice_bce_loss": dice_bce_loss
    }
)

# ==================================================
# 9. FINAL TEST EVALUATION
# ==================================================

print("\n========== TEST EVALUATION ==========")

TP = np.zeros(3, dtype=np.float64)
FP = np.zeros(3, dtype=np.float64)
FN = np.zeros(3, dtype=np.float64)

for path in test_files:

    image, mask = load_data(path, "test")

    prediction = model.predict(
        image[np.newaxis, ...],
        verbose=0
    )[0]

    predicted_mask = prediction >= 0.5
    actual_mask = mask >= 0.5

    for i in range(3):

        TP[i] += np.sum(
            predicted_mask[:, :, i] &
            actual_mask[:, :, i]
        )

        FP[i] += np.sum(
            predicted_mask[:, :, i] &
            ~actual_mask[:, :, i]
        )

        FN[i] += np.sum(
            ~predicted_mask[:, :, i] &
            actual_mask[:, :, i]
        )

for i, lesion in enumerate(LESIONS):

    dice = (
        2 * TP[i]
    ) / (
        2 * TP[i] + FP[i] + FN[i] + 1e-8
    )

    precision = TP[i] / (
        TP[i] + FP[i] + 1e-8
    )

    recall = TP[i] / (
        TP[i] + FN[i] + 1e-8
    )

    print(f"\n{lesion} Results")
    print("Dice Score:", round(dice, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))

print("\n========== PIPELINE COMPLETED ==========")
print("Best model:", MODEL_PATH)
