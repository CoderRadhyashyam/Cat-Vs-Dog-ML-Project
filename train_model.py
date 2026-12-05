
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

# Dataset folders
BASE_DIR = Path(__file__).parent
CAT_DIR = BASE_DIR / "Cat"
DOG_DIR = BASE_DIR / "Dog"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# Check folders
if not CAT_DIR.exists() or not DOG_DIR.exists():
    raise FileNotFoundError(
        "Please keep the Cat and Dog folders beside train_model.py"
    )

# Load images and automatically create training/validation splits
train_ds = tf.keras.utils.image_dataset_from_directory(
    BASE_DIR,
    class_names=["Cat", "Dog"],
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    BASE_DIR,
    class_names=["Cat", "Dog"],
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# Improve data-loading performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# Build the CNN model
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    layers.Rescaling(1.0 / 255),

    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Stop early if validation performance stops improving
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train the model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[early_stop]
)

# Evaluate the model
loss, accuracy = model.evaluate(val_ds)
print(f"Validation accuracy: {accuracy * 100:.2f}%")

# Save the trained model
model.save(BASE_DIR / "cat_dog_model.keras")
print("Model saved as cat_dog_model.keras")
