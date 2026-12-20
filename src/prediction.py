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
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def find_model_path(model_dir: str | Path | None = None) -> Path | None:
    directory = Path(model_dir) if model_dir is not None else PROJECT_ROOT / "models"
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    candidate = directory / "selected_model.keras"
    return candidate if candidate.exists() else None


def load_prediction_config(
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    path = (
        Path(config_path)
        if config_path is not None
        else PROJECT_ROOT / "models" / "preprocessing_config.json"
    )
    if not path.is_absolute():
        path = PROJECT_ROOT / path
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
    if path is not None and not path.is_absolute():
        path = PROJECT_ROOT / path
    if path is None:
        raise FileNotFoundError(
            f"No selected trained model was found at "
            f"{PROJECT_ROOT / 'models' / 'selected_model.keras'}."
        )
    if not path.is_file():
        raise FileNotFoundError(f"The trained model file was not found: {path}")

    try:
        return tf.keras.models.load_model(path)
    except Exception as error:
        raise RuntimeError(
            f"Unable to load the trained model from {path}: {error}"
        ) from error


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

    if not np.all(np.isfinite(prediction)):
        raise ValueError("The model returned invalid non-finite prediction values.")

    if len(names) == 2 and len(prediction) == 1:
        malignant_probability = float(prediction[0])
        if not 0 <= malignant_probability <= 1:
            raise ValueError("The model returned a value outside the expected probability range.")
        probabilities = np.array([1.0 - malignant_probability, malignant_probability])
    else:
        probabilities = prediction
        if len(probabilities) != len(names):
            raise ValueError("The model output does not match the configured class names.")
        if np.any(probabilities < 0) or probabilities.sum() <= 0:
            raise ValueError("The model returned invalid class probabilities.")

    probabilities = probabilities / probabilities.sum()
    predicted_index = int(np.argmax(probabilities))
    predicted_class = names[predicted_index]
    confidence = float(probabilities[predicted_index])
    probability_map = {
        names[index]: float(probabilities[index])
        for index in range(min(len(names), len(probabilities)))
    }

    return predicted_class, confidence, probability_map, processed