
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from data_loader import train_ds, val_ds

# Load the model we created
model = tf.keras.models.load_model(
    "dr_classification_model.keras"
)

# Read training labels
df = pd.read_csv("train_split.csv")

# Calculate class weights
classes = np.array([0, 1, 2, 3, 4])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=df["diagnosis"].values
)

class_weights = dict(zip(classes, weights))

print("Class weights:", class_weights)

# Save the best model during training
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "dr_best_model.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# Stop if validation performance stops improving
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Reduce learning rate when improvement slows
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    min_lr=0.000001
)

# Train the model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, reduce_lr]
)

# Save final training history
history_df = pd.DataFrame(history.history)
history_df.to_csv("training_history.csv", index=False)

# Save final model
model.save("dr_final_model.keras")

print("\nTRAINING COMPLETED!")
