
import os
import glob
import numpy as np
import cv2
import tensorflow as tf
from sklearn.model_selection import train_test_split

# ---------------- CONFIGURATION ----------------
BASE = "IDRiD_patches"
SIZE = 512
BATCH_SIZE = 2
EPOCHS = 15

# ---------------- IMAGE IDs ----------------
files = glob.glob(os.path.join(BASE, "train", "images", "*.png"))

image_ids = sorted(set(
    os.path.basename(f).split("_")[0] + "_" +
    os.path.basename(f).split("_")[1]
    for f in files
))

train_ids, val_ids = train_test_split(
    image_ids, test_size=0.2, random_state=42
)

# ---------------- PATCH FILES ----------------
def get_patch_files(ids):
    result = []
    for image_id in ids:
        result.extend(
            glob.glob(os.path.join(
                BASE, "train", "images", image_id + "_*.png"
            ))
        )
    return sorted(result)

train_files = get_patch_files(train_ids)
val_files = get_patch_files(val_ids)

print("Training patches:", len(train_files))
print("Validation patches:", len(val_files))

# ---------------- DATA LOADER ----------------
def load_data(path):
    filename = os.path.basename(path)

    image = cv2.imread(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype("float32") / 255.0

    masks = []
    for lesion in ["MA", "HE", "EX"]:
        mask_path = os.path.join(
            BASE, "train", lesion, filename
        )
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype("float32")
        masks.append(mask)

    mask = np.stack(masks, axis=-1)
    return image, mask

# ---------------- GENERATOR ----------------
def generator(files, batch_size):
    while True:
        np.random.shuffle(files)

        for start in range(0, len(files), batch_size):
            batch_files = files[start:start + batch_size]

            images = []
            masks = []

            for path in batch_files:
                image, mask = load_data(path)
                images.append(image)
                masks.append(mask)

            yield np.array(images), np.array(masks)

# ---------------- U-NET ----------------
def build_unet():
    inputs = tf.keras.Input((SIZE, SIZE, 3))

    def conv_block(x, filters):
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", activation="relu"
        )(x)
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", activation="relu"
        )(x)
        return x

    c1 = conv_block(inputs, 16)
    p1 = tf.keras.layers.MaxPooling2D()(c1)

    c2 = conv_block(p1, 32)
    p2 = tf.keras.layers.MaxPooling2D()(c2)

    c3 = conv_block(p2, 64)
    p3 = tf.keras.layers.MaxPooling2D()(c3)

    c4 = conv_block(p3, 128)
    p4 = tf.keras.layers.MaxPooling2D()(c4)

    bridge = conv_block(p4, 256)

    u4 = tf.keras.layers.UpSampling2D()(bridge)
    u4 = tf.keras.layers.Concatenate()([u4, c4])
    c5 = conv_block(u4, 128)

    u3 = tf.keras.layers.UpSampling2D()(c5)
    u3 = tf.keras.layers.Concatenate()([u3, c3])
    c6 = conv_block(u3, 64)

    u2 = tf.keras.layers.UpSampling2D()(c6)
    u2 = tf.keras.layers.Concatenate()([u2, c2])
    c7 = conv_block(u2, 32)

    u1 = tf.keras.layers.UpSampling2D()(c7)
    u1 = tf.keras.layers.Concatenate()([u1, c1])
    c8 = conv_block(u1, 16)

    outputs = tf.keras.layers.Conv2D(
        3, 1, activation="sigmoid"
    )(c8)

    return tf.keras.Model(inputs, outputs)

# ---------------- LOSS ----------------
def dice_bce_loss(y_true, y_pred):
    bce = tf.reduce_mean(
        tf.keras.losses.binary_crossentropy(y_true, y_pred)
    )

    axes = [1, 2]
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    denominator = tf.reduce_sum(y_true + y_pred, axis=axes)

    dice = (2.0 * intersection + 1e-6) / (
        denominator + 1e-6
    )

    return bce + (1.0 - tf.reduce_mean(dice))

# ---------------- TRAINING ----------------
model = build_unet()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss=dice_bce_loss
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "idrid_lesion_unet_best.keras",
        monitor="val_loss",
        save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )
]

train_gen = generator(train_files, BATCH_SIZE)
val_gen = generator(val_files, BATCH_SIZE)

history = model.fit(
    train_gen,
    steps_per_epoch=int(np.ceil(len(train_files) / BATCH_SIZE)),
    validation_data=val_gen,
    validation_steps=int(np.ceil(len(val_files) / BATCH_SIZE)),
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save("idrid_lesion_unet_final.keras")

print("Lesion segmentation training completed!")
