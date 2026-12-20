from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf


CONVOLUTION_TYPES = (
    tf.keras.layers.Conv2D,
    tf.keras.layers.SeparableConv2D,
    tf.keras.layers.DepthwiseConv2D,
)


def find_last_convolution_layer(model: tf.keras.Model) -> tf.keras.layers.Layer:
    """Find the last convolution-like layer in a model or nested model."""
    for layer in reversed(model.layers):
        if isinstance(layer, CONVOLUTION_TYPES):
            return layer

        if hasattr(layer, "layers"):
            for nested_layer in reversed(layer.layers):
                if isinstance(nested_layer, CONVOLUTION_TYPES):
                    return nested_layer

    raise ValueError("No convolutional layer was found in the selected model.")


def find_layer_by_name(model: tf.keras.Model, layer_name: str) -> tf.keras.layers.Layer:
    """Find a named layer directly or inside a nested Functional model."""
    try:
        return model.get_layer(layer_name)
    except ValueError:
        for layer in model.layers:
            if hasattr(layer, "get_layer"):
                try:
                    return layer.get_layer(layer_name)
                except ValueError:
                    continue
    raise ValueError(f"Layer '{layer_name}' was not found in the model.")


def make_gradcam_heatmap(
    model: tf.keras.Model,
    input_array: np.ndarray,
    pred_index: int | None = None,
    layer_name: str | None = None,
) -> np.ndarray:
    """Generate a normalized Grad-CAM heatmap for a model prediction."""
    if input_array.ndim == 3:
        input_array = np.expand_dims(input_array, axis=0)
    if input_array.ndim != 4:
        raise ValueError(
            "Grad-CAM input must have shape (height, width, channels) or "
            "(batch, height, width, channels)."
        )

    conv_layer = (
        find_layer_by_name(model, layer_name)
        if layer_name
        else find_last_convolution_layer(model)
    )
    if not isinstance(conv_layer, CONVOLUTION_TYPES):
        raise ValueError(f"Layer '{conv_layer.name}' is not a convolutional layer.")

    input_array = tf.convert_to_tensor(input_array, dtype=tf.float32)

    # Detect if conv_layer is inside a nested backbone (e.g., MobileNetV2, EfficientNetB0)
    base_model = None
    base_model_idx = None
    for idx, layer in enumerate(model.layers):
        if hasattr(layer, "layers"):
            try:
                if layer.get_layer(conv_layer.name) is conv_layer:
                    base_model = layer
                    base_model_idx = idx
                    break
            except ValueError:
                continue

    with tf.GradientTape() as tape:
        if base_model is not None:
            # 1. Nested transfer-learning model
            inner_grad_model = tf.keras.Model(
                inputs=base_model.inputs,
                outputs=[conv_layer.output, base_model.output],
            )
            x = input_array
            for layer in model.layers[:base_model_idx]:
                if not isinstance(layer, tf.keras.layers.InputLayer):
                    x = layer(x, training=False)

            conv_outputs, x = inner_grad_model(x, training=False)
            tape.watch(conv_outputs)

            for layer in model.layers[base_model_idx + 1:]:
                x = layer(x, training=False)
            predictions = x
        else:
            # 2. Flat Functional or Sequential model
            try:
                grad_model = tf.keras.Model(
                    inputs=model.inputs,
                    outputs=[conv_layer.output, model.output],
                )
                conv_outputs, predictions = grad_model(input_array, training=False)
            except ValueError:
                x = input_array
                conv_outputs = None
                for layer in model.layers:
                    if not isinstance(layer, tf.keras.layers.InputLayer):
                        x = layer(x, training=False)
                    if layer is conv_layer:
                        conv_outputs = x
                        tape.watch(conv_outputs)
                predictions = x

        if predictions.shape[-1] == 1:
            malignant_score = predictions[:, 0]
            target_index = (
                pred_index
                if pred_index is not None
                else int(malignant_score[0].numpy() >= 0.5)
            )
            if target_index not in (0, 1):
                raise ValueError("For a binary sigmoid model, pred_index must be 0 or 1.")
            target = malignant_score if target_index == 1 else 1 - malignant_score
        else:
            target_index = (
                pred_index
                if pred_index is not None
                else int(tf.argmax(predictions[0]).numpy())
            )
            if target_index < 0 or target_index >= predictions.shape[-1]:
                raise ValueError("pred_index is outside the model's output range.")
            target = predictions[:, target_index]

    gradients = tape.gradient(target, conv_outputs)
    if gradients is None:
        raise RuntimeError("Gradients could not be calculated for the selected model.")

    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled_gradients, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_value = tf.reduce_max(heatmap)

    if float(max_value.numpy()) == 0:
        return np.zeros(heatmap.shape, dtype=np.float32)
    return (heatmap / max_value).numpy()


def overlay_heatmap(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay a Grad-CAM heatmap on an RGB image."""
    original = np.asarray(original_image)
    if original.dtype != np.uint8:
        original = np.clip(original * 255.0, 0, 255).astype(np.uint8)

    heatmap_resized = cv2.resize(
        heatmap,
        (original.shape[1], original.shape[0]),
    )
    heatmap_resized = np.uint8(255 * heatmap_resized)
    color_map = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)
    return np.clip(
        (1 - alpha) * original + alpha * color_map,
        0,
        255,
    ).astype(np.uint8)