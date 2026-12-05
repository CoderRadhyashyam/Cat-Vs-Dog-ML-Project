
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "cat_dog_model.keras"
IMG_SIZE = (128, 128)

def predict_image(image_path):
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load and prepare the image
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize(IMG_SIZE)
        image_array = np.array(img, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

    # Model output: sigmoid probability for class Dog (1)
    probability = float(model.predict(image_array, verbose=0)[0][0])

    if probability >= 0.5:
        label = "Dog"
        confidence = probability * 100
    else:
        label = "Cat"
        confidence = (1 - probability) * 100

    print(f"\nPrediction: {label}")
    print(f"Model confidence: {confidence:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path_to_image")
        sys.exit(1)

    image_path = Path(sys.argv[1])

    if not image_path.is_file():
        print("Error: Image file not found.")
        sys.exit(1)

    try:
        predict_image(image_path)
    except Exception as error:
        print(f"Could not predict this image: {error}")
