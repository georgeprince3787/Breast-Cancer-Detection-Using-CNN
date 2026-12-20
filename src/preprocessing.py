from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


DEFAULT_IMAGE_SIZE = (224, 224)


def load_rgb_image(image_path: str | Path, target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    try:
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
            image = image.resize(target_size, Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.float32) / 255.0
    except (FileNotFoundError, UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Could not read image: {image_path}") from error


def preprocess_pil_image(image, target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    try:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image = image.resize(target_size, Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0
    except (AttributeError, OSError, ValueError) as error:
        raise ValueError("The uploaded image is invalid or cannot be processed.") from error


def find_image_files(dataset_dir: str | Path) -> list[Path]:
    supported_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    root = Path(dataset_dir)
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_extensions
    )


def infer_patient_id(image_path: str | Path) -> str | None:
    image_path = Path(image_path)

    for parent in image_path.parents:
        parts = parent.name.split("_")
        if len(parts) >= 3 and parts[0].upper() == "SOB" and parts[1].upper() in {"B", "M"}:
            return "_".join(parts[:3])

    parts = image_path.stem.split("_")
    if len(parts) >= 3 and parts[0].upper() == "SOB" and parts[1].upper() in {"B", "M"}:
        return "_".join(parts[:3])

    return None