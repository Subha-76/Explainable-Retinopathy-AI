import os

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from quality_utils import assess_image_quality
from gradcam_utils import generate_gradcam
from drive_segmentation_utils import (
    load_vessel_model,
    segment_blood_vessels,
)


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="DR Screening System",
    page_icon="👁️",
    layout="wide",
)


# --------------------------------
# MODEL LOADING
# --------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("dr_finetuned_best.keras")


@st.cache_resource
def load_vessel_model_cached():
    return load_vessel_model()


@st.cache_resource
def load_lesion_model():
    model_path = "idrid_lesion_unet_best.keras"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Lesion model not found: {model_path}")

    return tf.keras.models.load_model(model_path, compile=False)


# --------------------------------
# LESION SEGMENTATION
# --------------------------------

PATCH_SIZE = 512

LESION_NAMES = [
    "Microaneurysms (MA)",
    "Haemorrhages (HE)",
    "Hard Exudates (EX)",
]


def get_patch_positions(length):
    if length <= PATCH_SIZE:
        return [0]

    positions = list(range(0, length - PATCH_SIZE + 1, PATCH_SIZE))
    last_position = length - PATCH_SIZE

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


def predict_lesions(image_rgb, lesion_model):
    original_height, original_width = image_rgb.shape[:2]

    pad_height = max(0, PATCH_SIZE - original_height)
    pad_width = max(0, PATCH_SIZE - original_width)

    padded_image = cv2.copyMakeBorder(
        image_rgb,
        0,
        pad_height,
        0,
        pad_width,
        cv2.BORDER_REFLECT_101,
    )

    height, width = padded_image.shape[:2]
    y_positions = get_patch_positions(height)
    x_positions = get_patch_positions(width)

    probability_sum = np.zeros((height, width, 3), dtype=np.float32)
    count_map = np.zeros((height, width, 1), dtype=np.float32)

    batch_size = 2
    patches = []
    coordinates = []

    for y in y_positions:
        for x in x_positions:
            patch = padded_image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE,
            ]
            patch = patch.astype(np.float32) / 255.0

            patches.append(patch)
            coordinates.append((y, x))

            if len(patches) == batch_size:
                predictions = lesion_model.predict(
                    np.array(patches),
                    verbose=0,
                )

                for prediction, (py, px) in zip(predictions, coordinates):
                    probability_sum[
                        py:py + PATCH_SIZE,
                        px:px + PATCH_SIZE,
                    ] += prediction

                    count_map[
                        py:py + PATCH_SIZE,
                        px:px + PATCH_SIZE,
                    ] += 1

                patches = []
                coordinates = []

    if patches:
        predictions = lesion_model.predict(
            np.array(patches),
            verbose=0,
        )

        for prediction, (py, px) in zip(predictions, coordinates):
            probability_sum[
                py:py + PATCH_SIZE,
                px:px + PATCH_SIZE,
            ] += prediction

            count_map[
                py:py + PATCH_SIZE,
                px:px + PATCH_SIZE,
            ] += 1

    probability_map = probability_sum / np.maximum(count_map, 1e-7)

    probability_map = probability_map[
        :original_height,
        :original_width,
        :,
    ]

    return probability_map


def create_lesion_overlay(image, masks):
    colors = [
        (255, 0, 0),    # MA - Red
        (0, 255, 0),    # HE - Green
        (0, 100, 255),  # EX - Blue
    ]

    overlay = image.astype(np.float32).copy()

    for channel, color in enumerate(colors):
        selected = masks[:, :, channel]
        color_array = np.array(color, dtype=np.float32)

        overlay[selected] = (
            0.55 * overlay[selected] +
            0.45 * color_array
        )

    return np.clip(overlay, 0, 255).astype(np.uint8)


# --------------------------------
# LOAD MODELS
# --------------------------------

model = load_model()
vessel_model = load_vessel_model_cached()


# --------------------------------
# DR CLASS LABELS
# --------------------------------

class_names = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR",
]


# --------------------------------
# APPLICATION HEADER
# --------------------------------

st.title("Diabetic Retinopathy Screening")

st.caption(
    "AI-assisted retinal screening, lesion segmentation "
    "and explainable AI"
)

st.info(
    "This is an experimental screening-support prototype. "
    "It does not provide a medical diagnosis."
)

st.divider()


# --------------------------------
# IMAGE UPLOAD
# --------------------------------

st.subheader("Upload Retinal Image")

uploaded_file = st.file_uploader(
    "Choose a retinal fundus image",
    type=["jpg", "jpeg", "png"],
)


if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_array_original = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Retinal Image",
            use_container_width=True,
        )

    # --------------------------------
    # IMAGE QUALITY ASSESSMENT
    # --------------------------------

    st.divider()
    st.subheader("1. Image Quality Assessment")

    quality = assess_image_quality(image_array_original)

    q1, q2, q3 = st.columns(3)

    q1.metric(
        "Blur Score",
        f'{quality["blur_score"]:.2f}',
    )

    q2.metric(
        "Brightness",
        f'{quality["brightness_score"]:.2f}',
    )

    q3.metric(
        "Field of View",
        f'{quality["fov_ratio"] * 100:.1f}%',
    )

    if quality["warnings"]:
        st.warning("Potential image quality issues detected.")

        for warning in quality["warnings"]:
            st.write("⚠️", warning)

        st.info(
            "Please capture another retinal image if possible. "
            "Predictions are withheld when preliminary quality "
            "checks fail."
        )

    else:
        st.success("Image passed preliminary quality checks.")

        # --------------------------------
        # DR CLASSIFICATION
        # --------------------------------

        st.divider()
        st.subheader("2. DR Severity Classification")

        resized_image = image.resize((224, 224))

        image_array = np.array(
            resized_image,
            dtype=np.float32,
        ) / 255.0

        image_array = np.expand_dims(image_array, axis=0)

        with st.spinner("Analyzing retinal image..."):
            predictions = model.predict(image_array, verbose=0)

            predicted_class = int(np.argmax(predictions[0]))
            confidence = float(predictions[0][predicted_class])

        with col2:
            st.subheader("Screening Results")

            st.metric(
                "Predicted DR Grade",
                class_names[predicted_class],
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence * 100:.2f}%",
            )

            st.write("Class probability distribution")

            for i, name in enumerate(class_names):
                st.write(
                    f"{name}: "
                    f"{predictions[0][i] * 100:.2f}%"
                )
                st.progress(float(predictions[0][i]))

        # --------------------------------
        # SCREENING GUIDANCE
        # --------------------------------

        st.divider()
        st.subheader("3. Screening Guidance")

        if predicted_class == 0:
            st.success(
                "The model predicts No DR. "
                "This does not rule out retinal disease."
            )

        elif predicted_class == 1:
            st.info(
                "The model predicts Mild DR. "
                "Professional review is recommended."
            )

        else:
            st.warning(
                "The model predicts a potentially referable "
                "DR grade. Ophthalmologist assessment is recommended."
            )

        # --------------------------------
        # GRAD-CAM
        # --------------------------------

        st.divider()
        st.subheader("4. AI Explainability - Grad-CAM")

        with st.spinner("Generating Grad-CAM..."):
            heatmap, overlay = generate_gradcam(image_array, model)

        grad_col1, grad_col2 = st.columns(2)

        with grad_col1:
            st.image(
                heatmap,
                caption="Grad-CAM Heatmap",
                use_container_width=True,
            )

        with grad_col2:
            st.image(
                overlay,
                caption="Grad-CAM Overlay",
                use_container_width=True,
            )

        st.caption(
            "Highlighted regions indicate areas influencing "
            "the model's prediction, not confirmed lesions."
        )

        # --------------------------------
        # BLOOD VESSEL SEGMENTATION
        # --------------------------------

        st.divider()
        st.subheader("5. Retinal Blood Vessel Segmentation")

        with st.spinner("Segmenting blood vessels..."):
            vessel_probability, vessel_binary = segment_blood_vessels(
                image_array_original,
                vessel_model,
            )

        vessel_col1, vessel_col2 = st.columns(2)

        with vessel_col1:
            st.image(
                vessel_probability,
                caption="Vessel Probability Map",
                clamp=True,
                use_container_width=True,
            )

        with vessel_col2:
            st.image(
                vessel_binary,
                caption="Blood Vessel Segmentation",
                clamp=True,
                use_container_width=True,
            )

        st.success("Blood vessel segmentation completed.")

        # --------------------------------
        # IDRiD LESION SEGMENTATION
        # --------------------------------

        st.divider()
        st.subheader("6. Retinal Lesion Segmentation")

        st.write(
            "The IDRiD U-Net model predicts three lesion channels: "
            "microaneurysms, haemorrhages and hard exudates."
        )

        lesion_segmentation_completed = False

        try:
            with st.spinner(
                "Loading lesion model and analyzing retinal patches..."
            ):
                lesion_model = load_lesion_model()

                lesion_probabilities = predict_lesions(
                    image_array_original,
                    lesion_model,
                )

            # Provisional visualization threshold only.
            threshold = 0.5
            lesion_masks = lesion_probabilities >= threshold

            lesion_overlay = create_lesion_overlay(
                image_array_original,
                lesion_masks,
            )

            st.caption(
                "Visualization threshold: 0.50. This threshold "
                "has not yet been clinically or experimentally calibrated."
            )

            lesion_col1, lesion_col2 = st.columns(2)

            with lesion_col1:
                st.image(
                    lesion_overlay,
                    caption="Combined Lesion Overlay",
                    use_container_width=True,
                )

            with lesion_col2:
                st.image(
                    lesion_masks.astype(np.uint8) * 255,
                    caption="Combined Lesion Mask",
                    clamp=True,
                    use_container_width=True,
                )

            st.write("Individual lesion probability maps")

            ma_col, he_col, ex_col = st.columns(3)
            lesion_columns = [ma_col, he_col, ex_col]

            for index, column in enumerate(lesion_columns):
                with column:
                    st.write(LESION_NAMES[index])

                    st.image(
                        lesion_probabilities[:, :, index],
                        clamp=True,
                        use_container_width=True,
                    )

                    st.metric(
                        "Pixels above threshold",
                        f"{np.mean(lesion_masks[:, :, index]) * 100:.2f}%",
                    )

            st.success("Lesion segmentation inference completed.")
            lesion_segmentation_completed = True

            st.warning(
                "The IDRiD model was trained on IDRiD patches. "
                "Predictions on APTOS or other uploaded camera images "
                "are experimental and have not been validated. "
                "Highlighted regions are model predictions, not "
                "confirmed clinical lesions."
            )

        except Exception as error:
            st.error(f"Lesion segmentation failed: {error}")

            st.info(
                "Check that idrid_lesion_unet_best.keras "
                "is present in the project directory."
            )

        # --------------------------------
        # 7. RISK ASSESSMENT AND SUMMARY
        # --------------------------------

        st.divider()
        st.subheader("7. AI-Based Risk Assessment")

        # Experimental screening category based on predicted grade.
        # This is not a clinically validated risk score.
        if predicted_class == 0:
            risk_category = "Low"
            referral_status = "No referable DR predicted"
            recommendation = (
                "No DR is predicted. This does not rule out disease. "
                "Continue routine eye screening as advised by a doctor."
            )

        elif predicted_class == 1:
            risk_category = "Moderate"
            referral_status = "Professional review recommended"
            recommendation = (
                "Mild DR is predicted. Arrange professional retinal review."
            )

        else:
            risk_category = "High"
            referral_status = "Referable DR predicted"
            recommendation = (
                "A potentially referable DR grade is predicted. "
                "Prioritize ophthalmologist assessment."
            )

        risk_col1, risk_col2, risk_col3 = st.columns(3)

        with risk_col1:
            st.metric("Screening Risk Category", risk_category)

        with risk_col2:
            st.metric(
                "Predicted DR Grade",
                f"{predicted_class} - {class_names[predicted_class]}",
            )

        with risk_col3:
            st.metric(
                "Model Confidence",
                f"{confidence * 100:.2f}%",
            )

        st.write("**Referral Status:**", referral_status)

        if confidence < 0.60:
            st.warning(
                "Low model confidence. The prediction is uncertain. "
                "Prioritize manual review by a qualified doctor."
            )

        st.write("**Recommended Action:**")
        st.info(recommendation)

        st.divider()
        st.markdown("### Supporting AI Evidence")

        st.write("**Image Quality:** Passed preliminary checks")
        st.write("**Grad-CAM:** Generated")
        st.write("**Blood Vessel Segmentation:** Completed")

        if lesion_segmentation_completed:
            st.write(
                "**Lesion Segmentation:** Inference completed for "
                "MA, HE and EX (experimental)"
            )
        else:
            st.write("**Lesion Segmentation:** Failed or unavailable")

        st.caption(
            "Lesion predictions and Grad-CAM are supporting "
            "visualizations only. They are not confirmed clinical "
            "findings and are not used to calculate the risk category."
        )

        # --------------------------------
        # DOCTOR REVIEW
        # --------------------------------

        st.divider()
        st.subheader("8. Doctor Review")

        doctor_decision = st.selectbox(
            "Doctor Review Status",
            [
                "Pending Review",
                "Approved by Doctor",
                "Requires Further Examination",
                "Rejected by Doctor",
            ],
        )

        st.write("**Current Review Status:**", doctor_decision)

        st.warning(
            "Experimental AI screening support only. Results require "
            "qualified clinical review. The model's predictions must "
            "not be used as a standalone diagnosis."
        )
