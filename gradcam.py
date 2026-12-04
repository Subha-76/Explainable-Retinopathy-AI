
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
IMAGE_DIR = BASE_DIR / "train_images"

# Load trained model
model = tf.keras.models.load_model(
    BASE_DIR / "dr_finetuned_best.keras"
)

# Get MobileNetV2 from the trained model
base_model = model.get_layer("mobilenetv2_1.00_224")

# Select the last convolutional feature layer
last_conv_layer = base_model.get_layer("out_relu")

# Create a separate feature extraction model
feature_extractor = tf.keras.Model(
    inputs=base_model.input,
    outputs=[
        last_conv_layer.output,
        base_model.output
    ]
)

# Find MobileNetV2 position in the outer model
base_index = model.layers.index(base_model)

# Layers after MobileNetV2 form the classification head
classification_layers = model.layers[base_index + 1:]

# Select one image from test dataset
df = pd.read_csv(BASE_DIR / "test_split.csv")

image_id = df.iloc[0]["id_code"]
actual_grade = int(df.iloc[0]["diagnosis"])

matches = list(IMAGE_DIR.glob(str(image_id) + ".*"))

if not matches:
    raise FileNotFoundError(f"Image not found: {image_id}")

image_path = matches[0]

# Read original image
original = cv2.imread(str(image_path))
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

# Resize image
resized = cv2.resize(original, (224, 224))

# Normalize image
input_image = resized.astype("float32") / 255.0
input_image = np.expand_dims(input_image, axis=0)

# Apply MobileNetV2 preprocessing
preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(
    input_image * 255.0
)

# Generate Grad-CAM
with tf.GradientTape() as tape:

    # Extract convolutional features
    conv_outputs, base_outputs = feature_extractor(
        preprocessed,
        training=False
    )

    # Pass features through classification head
    x = base_outputs

    for layer in classification_layers:
        x = layer(x, training=False)

    predictions = x

    predicted_class = tf.argmax(predictions[0])
    class_score = predictions[:, predicted_class]

# Calculate gradients
gradients = tape.gradient(class_score, conv_outputs)

if gradients is None:
    raise ValueError("Gradients could not be calculated.")

# Average gradients
pooled_gradients = tf.reduce_mean(
    gradients,
    axis=(0, 1, 2)
)

# Generate heatmap
conv_outputs = conv_outputs[0]

heatmap = tf.reduce_sum(
    conv_outputs * pooled_gradients,
    axis=-1
)

heatmap = tf.maximum(heatmap, 0)

heatmap = heatmap / (
    tf.reduce_max(heatmap) + 1e-8
)

heatmap = heatmap.numpy()

# Resize heatmap
heatmap = cv2.resize(heatmap, (224, 224))
heatmap = np.uint8(255 * heatmap)

# Apply colour map
colored_heatmap = cv2.applyColorMap(
    heatmap,
    cv2.COLORMAP_JET
)

colored_heatmap = cv2.cvtColor(
    colored_heatmap,
    cv2.COLOR_BGR2RGB
)

# Overlay heatmap
overlay = cv2.addWeighted(
    resized,
    0.6,
    colored_heatmap,
    0.4,
    0
)

# Prediction details
predicted_grade = int(predicted_class.numpy())

confidence = float(
    predictions[0, predicted_grade].numpy()
)

print("\nGRAD-CAM RESULTS")
print("Image ID:", image_id)
print("Actual DR Grade:", actual_grade)
print("Predicted DR Grade:", predicted_grade)
print("Confidence:", round(confidence * 100, 2), "%")

# Display results
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(resized)
plt.title("Original Retinal Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(heatmap, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title("Grad-CAM Overlay")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    BASE_DIR / "gradcam_result.png",
    dpi=300
)

plt.show()

print("\nGRAD-CAM COMPLETED!")
