
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "cat_dog_model.keras"
IMG_SIZE = (128, 128)

model = tf.keras.models.load_model(MODEL_PATH)

print("Model output shape:", model.output_shape)
print("Final activation:", model.layers[-1].activation.__name__)

for folder in ["Cat", "Dog"]:
    folder_path = BASE_DIR / folder

    print(f"\nTesting folder: {folder}")

    files = [
        p for p in folder_path.iterdir()
        if p.is_file() and p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
    ]

    for path in files[:5]:
        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img = img.resize(IMG_SIZE)
                arr = np.array(img, dtype=np.float32)
                arr = np.expand_dims(arr, axis=0)

            probability = float(
                model.predict(arr, verbose=0)[0][0]
            )

            predicted = "Dog" if probability >= 0.5 else "Cat"

            print(
                f"{path.name}: {predicted} "
                f"(dog score: {probability:.4f})"
            )

        except Exception as error:
            print(f"{path.name}: ERROR - {error}")

test_image = BASE_DIR / "Cat" / "100.jpg"

with Image.open(test_image) as img:
    print("\nActual image size:", img.size)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)

probability = float(model.predict(arr, verbose=0)[0][0])

print("Cat probability:", round((1 - probability) * 100, 2), "%")
print("Dog probability:", round(probability * 100, 2), "%")

from PIL import Image

test_image = BASE_DIR / "Cat" / "100.jpg"

img = Image.open(test_image)
img.show()