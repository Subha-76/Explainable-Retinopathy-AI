
import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "drive_unet_best.keras"

def load_vessel_model():
    return tf.keras.models.load_model(MODEL_PATH)

def segment_blood_vessels(image, model):
    # Extract green channel
    green = image[:, :, 1]

    # Resize and normalize
    resized = cv2.resize(green, (512, 512))
    input_image = resized.astype("float32") / 255.0
    input_image = input_image[np.newaxis, ..., np.newaxis]

    # Predict vessel probability
    prediction = model.predict(input_image, verbose=0)[0, :, :, 0]

    # Estimate retinal field of view
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, threshold = cv2.threshold(
        gray, 10, 255, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    fov = np.zeros(gray.shape, dtype=np.uint8)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(fov, [largest], -1, 255, -1)

    fov = cv2.resize(
        fov, (512, 512),
        interpolation=cv2.INTER_NEAREST
    )

    prediction *= (fov > 0)

    # Binary vessel map
    binary = (prediction > 0.5).astype(np.uint8) * 255

    return prediction, binary
