
from pathlib import Path
from PIL import Image, ImageFile

# Project folders
BASE_DIR = Path(__file__).parent
FOLDERS = [BASE_DIR / "Cat", BASE_DIR / "Dog"]

# Do not accept truncated or corrupted images
ImageFile.LOAD_TRUNCATED_IMAGES = False

valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

checked = 0
removed = 0

for folder in FOLDERS:
    if not folder.exists():
        print(f"Folder not found: {folder}")
        continue

    print(f"\nChecking folder: {folder.name}")

    for file_path in folder.iterdir():
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in valid_extensions:
            continue

        checked += 1

        try:
            with Image.open(file_path) as img:
                img.verify()

            # Verify that the image can actually be decoded
            with Image.open(file_path) as img:
                img.load()

                if img.mode not in ("RGB", "L", "RGBA"):
                    raise ValueError(
                        f"Unsupported image mode: {img.mode}"
                    )

        except Exception as error:
            print(f"Removing invalid image: {file_path.name}")
            print(f"Reason: {error}")

            try:
                file_path.unlink()
                removed += 1
            except OSError as delete_error:
                print(f"Could not remove file: {delete_error}")

print("\nDataset cleaning complete!")
print(f"Images checked: {checked}")
print(f"Invalid images removed: {removed}")
