
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "cat_dog_model_v2.keras"
IMG_SIZE = (160, 160)

# Load the newly trained model
model = tf.keras.models.load_model(MODEL_PATH)


def predict_image(image_path):
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize(IMG_SIZE)

        image_array = np.array(img, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

    # Model output: probability of Dog (class 1)
    dog_probability = float(
        model.predict(image_array, verbose=0)[0][0]
    )

    if dog_probability >= 0.5:
        label = "Dog"
        confidence = dog_probability * 100
    else:
        label = "Cat"
        confidence = (1 - dog_probability) * 100

    print(f"\nPrediction: {label}")
    print(f"Model confidence: {confidence:.2f}%")
    print(f"Cat score: {(1 - dog_probability) * 100:.2f}%")
    print(f"Dog score: {dog_probability * 100:.2f}%")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: python predict_v2.py "path_to_image"')
        sys.exit(1)

    image_path = Path(sys.argv[1])

    if not image_path.is_file():
        print("Error: Image file not found.")
        sys.exit(1)

    try:
        predict_image(image_path)
    except Exception as error:
        print(f"Could not predict this image: {error}")
