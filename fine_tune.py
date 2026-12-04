
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from data_loader import train_ds, val_ds

# Load the best model from initial training
model = tf.keras.models.load_model(
    "dr_best_model.keras"
)

# Access MobileNetV2
base_model = model.get_layer("mobilenetv2_1.00_224")

# Unfreeze the base model
base_model.trainable = True

# Freeze earlier layers; fine-tune only the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

# Recompile with a very small learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Calculate class weights from training data
df = pd.read_csv("train_split.csv")

classes = np.array([0, 1, 2, 3, 4])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=df["diagnosis"].values
)

class_weights = dict(zip(classes, weights))
print("\nTRAINING CLASS DISTRIBUTION")

print(df["diagnosis"].value_counts().sort_index())

print("\nCLASS WEIGHTS")

for grade, weight in class_weights.items():
    print(f"Grade {grade}: {weight:.4f}")

# Save the best fine-tuned model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "dr_finetuned_best.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Fine-tune
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop]
)

model.save("dr_finetuned_final.keras")

print("FINE-TUNING COMPLETED!")
