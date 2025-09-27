import os
import argparse
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json

def train_model(train_dir, val_dir, output_model, epochs=10, batch_size=16):
    IMG_SIZE = (224, 224)

    # Data generators
    train_datagen = ImageDataGenerator(rescale=1./255)
    val_datagen = ImageDataGenerator(rescale=1./255)

    # Automatically detects classes from folder names
    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical"
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical"
    )

    # Base model
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(len(train_gen.class_indices), activation="softmax")
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    # Train model
    model.fit(train_gen, validation_data=val_gen, epochs=epochs)

    # Save model
    os.makedirs(os.path.dirname(output_model), exist_ok=True)
    model.save(output_model)
    print(f"✅ Model saved at {output_model}")
    print("Classes:", train_gen.class_indices)

    # Save class indices for Streamlit
    os.makedirs("models", exist_ok=True)
    with open("models/class_indices.json", "w") as f:
        json.dump(train_gen.class_indices, f)
    print("✅ Class indices saved at models/class_indices.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", default="data/train")
    parser.add_argument("--val_dir", default="data/val")
    parser.add_argument("--output_model", default="models/wound_model.h5")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    train_model(args.train_dir, args.val_dir, args.output_model, args.epochs, args.batch_size)
