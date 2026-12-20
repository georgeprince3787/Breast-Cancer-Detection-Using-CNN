import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.explainability import make_gradcam_heatmap, overlay_heatmap
from src.prediction import load_model, load_prediction_config, predict_image


st.set_page_config(
    page_title="Breast Cancer Detection System",
    page_icon=":microscope:",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main { background-color: #f7f9fc; }
    .stApp header { background: transparent; }
    .metric-card {
        padding: 1rem;
        border-radius: 0.75rem;
        background: #ffffff;
        border: 1px solid #e5e9f2;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_model()


def show_home():
    st.title("BREAST CANCER DETECTION SYSTEM")
    st.write(
        "An educational deep-learning prototype for exploring benign and malignant "
        "patterns in breast histopathology images."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Task", "Binary classification")
    col2.metric("Input", "Histopathology image")
    col3.metric("Output", "Benign / malignant")

    st.subheader("How it works")
    st.write(
        "Upload a JPEG or PNG breast tissue image. The application preprocesses it "
        "to the model's required size, runs inference, and optionally displays a "
        "Grad-CAM visualization of regions that contributed to the prediction."
    )
    st.info(
        "This tool is a research prototype and is not a clinically validated medical "
        "device. It must not be used to make a diagnosis or replace professional "
        "medical evaluation."
    )


def show_prediction(model):
    st.header("Upload and analyze an image")
    uploaded_file = st.file_uploader(
        "Choose a histopathology image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.info("No image uploaded yet.")
        return

    try:
        uploaded_file.seek(0)
        image = Image.open(uploaded_file)
        image.verify()
        uploaded_file.seek(0)
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("The uploaded file is not a valid readable image.")
        return

    original_column, result_column = st.columns([1, 1])
    with original_column:
        st.subheader("Image preview")
        st.image(image, use_container_width=True)

    try:
        config = load_prediction_config()
    except (OSError, ValueError) as error:
        st.error(f"Could not read the preprocessing configuration: {error}")
        return
    class_names = config.get("class_names", ["benign", "malignant"])

    try:
        predicted_class, confidence, probability_map, processed = predict_image(
            model,
            image,
            class_names,
        )
    except Exception as error:
        st.error(str(error))
        return

    with result_column:
        st.subheader("Prediction")
        st.markdown(
            f"<div class='metric-card'><h3>{predicted_class.upper()}</h3>"
            f"<p>Confidence: {confidence:.2%}</p></div>",
            unsafe_allow_html=True,
        )

        st.subheader("Class probabilities")
        classes = list(probability_map.keys())
        percentages = [value * 100 for value in probability_map.values()]
        fig, axis = plt.subplots(figsize=(6, 3.5))
        try:
            bars = axis.bar(classes, percentages, color=["#4c9f70", "#dc6b6b"])
            axis.set_ylim(0, 100)
            axis.set_ylabel("Probability (%)")
            axis.set_xlabel("Class")
            axis.set_title("Predicted class probabilities")
            axis.grid(axis="y", linestyle="--", alpha=0.35)
            axis.set_axisbelow(True)
            for bar, value in zip(bars, percentages):
                axis.annotate(
                    f"{value:.1f}%",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center",
                    va="bottom",
                    xytext=(0, 4),
                    textcoords="offset points",
                )
            fig.tight_layout()
            st.pyplot(fig)
        finally:
            plt.close(fig)

    st.subheader("Explainability")
    try:
        heatmap = make_gradcam_heatmap(model, processed)
        heatmap_overlay = overlay_heatmap(image, heatmap)

        heat_column, overlay_column = st.columns(2)
        with heat_column:
            st.write("Grad-CAM heatmap")
            fig, axis = plt.subplots(figsize=(5, 5))
            try:
                axis.imshow(heatmap, cmap="jet")
                axis.axis("off")
                st.pyplot(fig)
            finally:
                plt.close(fig)
        with overlay_column:
            st.write("Original and Grad-CAM overlay")
            st.image(heatmap_overlay, use_container_width=True)
    except Exception as error:
        st.warning(f"Grad-CAM could not be generated: {error}")

    st.warning(
        "The highlighted regions indicate model attention and do not prove a medical "
        "diagnosis. Confidence values describe model output, not clinical certainty."
    )


def show_project_information():
    st.header("Project information")
    st.write(
        "This project compares a custom convolutional neural network with transfer "
        "learning using MobileNetV2 and EfficientNetB0."
    )
    st.markdown(
        """
        **Recommended workflow**

        1. Place the prepared BreakHis dataset in `dataset/`.
        2. Run `01_Data_Exploration.ipynb`.
        3. Run `02_Data_Preprocessing.ipynb`.
        4. Run `03_CNN_Model_Training.ipynb`.
        5. Run `04_Transfer_Learning.ipynb`.
        6. Run `05_Model_Evaluation.ipynb`.
        7. Run `06_GradCAM_Explainability.ipynb`.

        The test set is untouched until notebook 05. Model selection must use validation
        performance rather than test-set performance.
        """
    )
    st.subheader("Model details")
    try:
        st.json(load_prediction_config())
    except (OSError, ValueError) as error:
        st.error(f"Could not read the preprocessing configuration: {error}")


def show_disclaimer():
    st.header("Medical disclaimer")
    st.error(
        "This application is an educational research prototype only. It is not "
        "clinically validated and must not be used for diagnosis, treatment decisions, "
        "or self-assessment. Consult a qualified healthcare professional for any medical concern."
    )


def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select page",
        ["Home", "Prediction", "Project information", "Medical disclaimer"],
    )

    if page == "Home":
        show_home()
        return

    if page == "Project information":
        show_project_information()
        return

    if page == "Medical disclaimer":
        show_disclaimer()
        return

    try:
        model = get_model()
    except (FileNotFoundError, RuntimeError) as error:
        st.error(str(error))
        st.info(
            "Run the training notebooks first. The application expects "
            "`models/selected_model.keras` and, optionally, "
            "`models/preprocessing_config.json`."
        )
        return

    show_prediction(model)


if __name__ == "__main__":
    main()
