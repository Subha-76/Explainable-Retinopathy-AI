
import tensorflow as tf
from tensorflow.keras import layers, Model

# Model settings
IMG_SIZE = 224
NUM_CLASSES = 5

# Load pretrained MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# Build classification model
inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

# Our data loader produces pixel values between 0 and 1
x = layers.Rescaling(255.0)(inputs)

# MobileNetV2 preprocessing
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

# Extract image features
x = base_model(x, training=False)

# Classification layers
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = Model(inputs, outputs)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display architecture
model.summary()

# Save initial model
model.save("dr_classification_model.keras")

print("\nMODEL CREATED SUCCESSFULLY!")
