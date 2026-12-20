from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import tensorflow as tf
except ImportError:
    tf = None

from src.preprocessing import preprocess_pil_image


CLASS_NAMES = ["benign", "malignant"]


def find_model_path(model_dir: str | Path = "models") -> Path | None:
    candidates = [
        Path(model_dir) / "selected_model.keras",
        Path(model_dir) / "custom_cnn.keras",
        Path(model_dir) / "selected_model.h5",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_prediction_config(config_path: str | Path = "models/preprocessing_config.json") -> dict[str, Any]:
    path = Path(config_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    return {
        "class_names": CLASS_NAMES,
        "image_size": [224, 224],
        "model_architecture": "unknown",
    }


def load_model(model_path: str | Path | None = None):
    """Load a trained model once and return it for reuse."""
    if tf is None:
        raise RuntimeError("TensorFlow is not installed.")

    path = Path(model_path) if model_path else find_model_path()
    if path is None:
        raise FileNotFoundError(
            "No trained model was found. Execute notebook 03 or 04 to train and save "
            "models/selected_model.keras first."
        )

    try:
        return tf.keras.models.load_model(path)
    except Exception as error:
        raise RuntimeError(f"Unable to load the trained model from {path}.") from error


def predict_image(
    model,
    image: Image.Image,
    class_names: list[str] | None = None,
) -> tuple[str, float, dict[str, float], np.ndarray]:
    """Run inference and return the class, confidence, probabilities, and preprocessed image."""
    if image is None:
        raise ValueError("Please upload a valid image.")

    config = load_prediction_config()
    names = class_names or config.get("class_names", CLASS_NAMES)
    image_size = tuple(config.get("image_size", [224, 224]))

    processed = preprocess_pil_image(image, image_size)
    prediction = model.predict(processed[np.newaxis, ...], verbose=0)
    prediction = np.asarray(prediction).reshape(-1)

    if len(names) == 2 and len(prediction) == 1:
        malignant_probability = float(prediction[0])
        probabilities = np.array([1.0 - malignant_probability, malignant_probability])
    else:
        probabilities = prediction

    probabilities = probabilities / probabilities.sum() if probabilities.sum() != 0 else probabilities
    predicted_index = int(np.argmax(probabilities))
    predicted_class = names[predicted_index]
    confidence = float(probabilities[predicted_index])
    probability_map = {
        names[index]: float(probabilities[index])
        for index in range(min(len(names), len(probabilities)))
    }

    return predicted_class, confidence, probability_map, processed