import os
from pathlib import Path
from io import BytesIO

import boto3
import numpy as np
import streamlit as st
import tensorflow as tf
from botocore.exceptions import BotoCoreError, ClientError
from PIL import Image, UnidentifiedImageError
from tensorflow import keras
from tensorflow.keras import layers

from s3_utils import upload_submission_to_s3


MODEL_SIZE = (224, 224)
WEIGHTS_PATH = Path(__file__).parent / "complete_base_cnn_weights.weights.h5"
IMAGE_FORMATS = {
    "JPEG": ("jpg", "image/jpeg"),
    "PNG": ("png", "image/png"),
    "BMP": ("bmp", "image/bmp"),
    "WEBP": ("webp", "image/webp"),
}


@st.cache_resource
def load_model() -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(224, 224, 3)),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="Base_CNN",
    )
    model.load_weights(WEIGHTS_PATH)
    return model


def prepare_image(image_bytes: bytes) -> np.ndarray:
    with Image.open(BytesIO(image_bytes)) as image:
        image = image.convert("RGB").resize(MODEL_SIZE, Image.Resampling.BILINEAR)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def get_image_format(image_bytes: bytes) -> tuple[str, str]:
    with Image.open(BytesIO(image_bytes)) as image:
        image_format = image.format
    if image_format not in IMAGE_FORMATS:
        raise ValueError(f"Unsupported image format: {image_format}")
    return IMAGE_FORMATS[image_format]


@st.cache_resource
def get_s3_client():
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    return boto3.client("s3", region_name=region)


def save_submission_to_s3(
    image_bytes: bytes,
    image_extension: str,
    image_content_type: str,
    predicted_class: str,
    malignant_probability: float,
) -> str:
    bucket_name = os.getenv("S3_BUCKET_NAME")
    if not bucket_name:
        raise ValueError("S3_BUCKET_NAME is not set.")

    return upload_submission_to_s3(
        get_s3_client(),
        bucket_name,
        image_bytes,
        image_extension,
        image_content_type,
        predicted_class,
        malignant_probability,
    )


st.set_page_config(page_title="Skin Lesion Classifier", page_icon="🔬")
st.title("Skin Lesion Image Classifier")
st.write(
    "Upload a skin lesion image to see the model's prediction. "
    "This tool is for educational purposes only and is not a medical diagnosis."
)
st.info(
    "The uploaded image and prediction are sent to the configured S3 bucket "
    "only if you check the consent box below."
)

uploaded_image = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
)

if uploaded_image is not None:
    st.image(uploaded_image, caption="Uploaded image", use_container_width=True)
    consent_to_s3 = st.checkbox(
        "I consent to upload the original image and prediction to S3."
    )

    if st.button("Predict", type="primary"):
        image_bytes = uploaded_image.getvalue()
        try:
            input_image = prepare_image(image_bytes)
            image_extension, image_content_type = get_image_format(image_bytes)
        except (UnidentifiedImageError, OSError, ValueError) as error:
            st.error(f"Could not read the uploaded image: {error}")
        else:
            try:
                model = load_model()
            except (OSError, ValueError) as error:
                st.error(f"Could not load the trained model weights: {error}")
            else:
                malignant_probability = float(
                    model.predict(input_image, verbose=0)[0][0]
                )
                predicted_class = (
                    "Malignant" if malignant_probability >= 0.5 else "Benign"
                )

                st.subheader(f"Model prediction: {predicted_class}")
                st.metric(
                    "Model score for malignant",
                    f"{malignant_probability:.1%}",
                )
                st.warning(
                    "This result is not a diagnosis. Skin conditions must be "
                    "assessed by a qualified healthcare professional. If you "
                    "are concerned about a lesion, contact a dermatologist."
                )

                if consent_to_s3:
                    try:
                        s3_location = save_submission_to_s3(
                            image_bytes,
                            image_extension,
                            image_content_type,
                            predicted_class,
                            malignant_probability,
                        )
                    except (BotoCoreError, ClientError, ValueError) as error:
                        st.error(f"Could not save this submission to S3: {error}")
                    else:
                        st.success(f"Image and prediction saved to {s3_location}")
                else:
                    st.caption("This image and prediction were not saved to S3.")
