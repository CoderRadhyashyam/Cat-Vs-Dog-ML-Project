
from pathlib import Path
from PIL import Image, ImageOps
import os

BASE_DIR = Path(__file__).parent
FOLDERS = [BASE_DIR / "Cat", BASE_DIR / "Dog"]

converted = 0
removed = 0

for folder in FOLDERS:
    print(f"\nProcessing {folder.name} images...")

    for path in folder.iterdir():
        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }:
            continue

        temp_path = path.with_name(path.name + ".tmp.jpg")

        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img)
                img = img.convert("RGB")
                img.save(temp_path, format="JPEG", quality=95)

            # Replace the original with a standard RGB JPEG.
            os.replace(temp_path, path)
            converted += 1

        except Exception as error:
            print(f"Removing unreadable image: {path.name}")
            print(f"Reason: {error}")

            if temp_path.exists():
                temp_path.unlink()

            try:
                path.unlink()
                removed += 1
            except OSError:
                print("Could not remove this file.")

print("\nImage conversion complete!")
print(f"Images converted: {converted}")
print(f"Unreadable images removed: {removed}")
