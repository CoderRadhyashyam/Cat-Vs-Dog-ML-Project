
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# Project paths
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "cat_dog_model_v2.keras"
IMG_SIZE = (160, 160)

st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐱",
    layout="centered",
)

st.title("🐱 Cat vs Dog Classifier 🐶")
st.write("Upload an image to find out whether it contains a cat or a dog.")

# Load the improved model only once
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


# Check that the model file exists
if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH.name}")
    st.info("Make sure cat_dog_model_v2.keras is in the same folder as app.py.")
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

uploaded_file = st.file_uploader(
    "Choose a cat or dog image",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
)

if uploaded_file is not None:
    try:
        with Image.open(uploaded_file) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")

        st.image(
            image,
            caption="Your uploaded image",
            use_container_width=True,
        )

        if st.button("Predict Image", type="primary"):
            with st.spinner("Analyzing image..."):
                resized_image = image.resize(IMG_SIZE)

                image_array = np.array(
                    resized_image, dtype=np.float32
                )
                image_array = np.expand_dims(image_array, axis=0)

                # The model already includes input rescaling.
                dog_probability = float(
                    model.predict(image_array, verbose=0)[0][0]
                )

            cat_probability = 1.0 - dog_probability

            if dog_probability >= 0.5:
                label = "Dog 🐶"
                confidence = dog_probability
            else:
                label = "Cat 🐱"
                confidence = cat_probability

            st.success(f"Prediction: {label}")
            st.metric(
                "Model confidence",
                f"{confidence * 100:.2f}%",
            )

            st.write("### Prediction scores")
            st.write(f"🐱 Cat: {cat_probability * 100:.2f}%")
            st.progress(float(cat_probability))

            st.write(f"🐶 Dog: {dog_probability * 100:.2f}%")
            st.progress(float(dog_probability))

            st.caption(
                "Confidence scores are model estimates and do not "
                "guarantee that every prediction is correct."
            )

    except Exception as error:
        st.error(f"Could not process this image: {error}")
