# Breast Cancer Detection Using CNN and Deep Learning

An end-to-end breast histopathology image classification project using a custom Convolutional Neural Network (CNN) and transfer learning. The project includes data exploration, patient-aware preprocessing, model training, evaluation, Grad-CAM explainability, and a Streamlit inference application.

## 🚀 Live Streamlit Application

**Try the deployed application here:**

[**Open Breast Cancer Detection Web App**](https://breast-cancer-detection-using-cnn-ytrwpjrfvajei8wemlmlkb.streamlit.app/)

The application allows users to upload breast histopathology images and view the predicted class, confidence score, class probability chart, and Grad-CAM visualization.

> **Medical Disclaimer:** This application is an educational machine-learning prototype and is not intended for clinical diagnosis or medical decision-making.

## Overview

The system distinguishes between benign and malignant breast tissue image patches. It demonstrates an end-to-end deep-learning workflow for histopathology image classification.

## Problem Statement

Manual review of breast histopathology slides is time-consuming and requires expert pathologists. This project demonstrates a reproducible image-classification workflow that can assist research analysis. It does not replace professional medical judgment.

## Objectives

- Explore and validate a public breast histopathology dataset.
- Prevent patient-level data leakage.
- Compare a custom CNN with MobileNetV2 and EfficientNetB0.
- Evaluate predictions on a completely untouched test set.
- Provide transparent Grad-CAM visualizations.
- Offer a functional Streamlit image-upload interface.

## Technologies Used

- Python
- TensorFlow and Keras
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- Pillow and OpenCV
- Streamlit
- Jupyter Notebook

## Dataset

The preferred dataset is [BreakHis](https://www.kaggle.com/datasets/ambarish/breakhis), the Breast Cancer Histopathological Image Database.

BreakHis contains microscopic images of breast tumor tissue. It may include images from the same patient at different magnifications and views, so patient-level grouping is required.

BreakHis should be obtained through Kaggle or another legitimate source and used according to the dataset provider's terms. The provider's current citation and license information should be recorded before redistribution or publication.

Place the prepared dataset at:

```text
dataset/
├── benign/
└── malignant/
```

If a Kaggle download requires authentication, download the archive manually, extract it under `dataset/`, and run the notebooks. Do not commit the dataset to GitHub.

### Dataset Citation

Spanhol, F. A., Oliveira, L. S., Petitjean, C., and Heutte, L. "A Dataset for Breast Cancer Histopathological Image Classification." IEEE Transactions on Biomedical Engineering, 2016.

## Project Architecture

```text
Breast Cancer Detection Using CNN/
│
├── notebooks/
│   ├── 01_Data_Exploration.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_CNN_Model_Training.ipynb
│   ├── 04_Transfer_Learning.ipynb
│   ├── 05_Model_Evaluation.ipynb
│   └── 06_GradCAM_Explainability.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── prediction.py
│   └── explainability.py
│
├── models/
├── outputs/
├── app.py
├── extract_dataset.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

Models and evaluation outputs are generated in `models/` and `outputs/`.

## Custom CNN Architecture

The custom model uses:

- Convolutional layers
- Batch normalization
- Max pooling
- Dropout
- Global average pooling
- Dense classification layers

The training notebook applies early stopping, learning-rate reduction, model checkpointing, and reproducible seeds.

## Transfer Learning

MobileNetV2 and EfficientNetB0 are initialized with ImageNet weights and compared under comparable batch sizes and epochs.

Each model uses a frozen feature extractor for initial training, followed by controlled fine-tuning of selected top layers.

## Model Details

The selected model configuration is:

```json
{
  "class_names": [
    "benign",
    "malignant"
  ],
  "image_size": [
    224,
    224
  ],
  "batch_size": 32,
  "model_architecture": "efficientnetb0"
}
```

The architecture value represents the selected EfficientNetB0 model and should match the actual saved model and preprocessing configuration.

## Preprocessing

- Images are converted to RGB.
- Images are resized to 224 × 224 pixels.
- Pixel values are rescaled to the 0–1 range.
- BreakHis patient identifiers are used for patient-level grouping before stratified train, validation, and test splitting.
- The test set is held out from training and model selection.

Training augmentation includes rotation, horizontal and vertical flipping, zooming, and width and height shifting where appropriate.

## Recommended Workflow

Run the notebooks in the following order:

1. `01_Data_Exploration.ipynb`
2. `02_Data_Preprocessing.ipynb`
3. `03_CNN_Model_Training.ipynb`
4. `04_Transfer_Learning.ipynb`
5. `05_Model_Evaluation.ipynb`
6. `06_GradCAM_Explainability.ipynb`

The test set remains untouched until notebook 05. Model selection must use validation performance rather than test-set performance.

## Training Procedure

1. Start with the data exploration notebook.
2. Build patient-aware splits in preprocessing.
3. Train the custom CNN.
4. Train MobileNetV2 and EfficientNetB0.
5. Select the transfer model using validation performance only.
6. Evaluate the final selected model once on the untouched test set.
7. Generate Grad-CAM visualizations.

## Evaluation Metrics

The evaluation notebook reports:

- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- Sensitivity
- ROC-AUC
- Confusion matrix
- Classification report
- Precision-recall curve
- ROC curve

Misclassified, false-positive, and false-negative images are reviewed.

Sensitivity is especially important because false negatives may be harmful in a medical context. Specificity is important because false positives can create avoidable concern and additional investigations.

## Grad-CAM Explainability

Grad-CAM produces a class-discriminative heatmap from convolutional feature maps.

The highlighted regions show where the selected model focused for a prediction. They do not establish causality or prove that a tissue region contains cancer.

## Streamlit Application Features

The deployed Streamlit application supports:

- Professional navigation and layout
- JPG, JPEG, and PNG image uploads
- Image preview
- Model inference
- Predicted class (Benign or Malignant)
- Confidence score
- Class probability chart
- Grad-CAM visualization
- Clear missing-model and invalid-image handling
- Medical disclaimer

**Live Application:** [Launch the Streamlit App](https://breast-cancer-detection-using-cnn-ytrwpjrfvajei8wemlmlkb.streamlit.app/)

The application loads the trained model rather than retraining it at startup. It intentionally does not provide medical diagnoses.

## Installation

Use Python 3.11 for this dependency set. TensorFlow does not provide a compatible wheel for Python 3.15.

Install Python 3.11 first, then create a fresh virtual environment and install dependencies:

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name breast-cancer-cnn
```

If `.venv` already exists and was created with an unsupported Python version, deactivate it and remove it before running the commands above. Do not reuse that environment.

On macOS or Linux, use:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running the Notebooks

Open Jupyter and execute the notebooks in the recommended order:

```bash
jupyter notebook
```

1. `notebooks/01_Data_Exploration.ipynb`
2. `notebooks/02_Data_Preprocessing.ipynb`
3. `notebooks/03_CNN_Model_Training.ipynb`
4. `notebooks/04_Transfer_Learning.ipynb`
5. `notebooks/05_Model_Evaluation.ipynb`
6. `notebooks/06_GradCAM_Explainability.ipynb`

Notebook training settings can be reduced with smaller image sizes, batches, and epochs when hardware resources are limited.

## Running the Streamlit Application Locally

After a model has been generated by the training notebooks:

```bash
streamlit run app.py
```

The application reports clearly if `models/selected_model.keras` is missing.

## Results

Genuine training outputs and benchmark results should be reported only after running the notebooks on the prepared dataset. Do not interpret missing results as model performance.

## Limitations

- Histopathology classification may not generalize across hospitals or scanners.
- Image-level patch performance does not establish slide-level or patient-level diagnostic accuracy.
- Dataset imbalance and magnification-specific patterns can cause bias.
- Patient-aware splitting may not be possible for every dataset layout.
- Grad-CAM indicates model attention, not medically causal features.
- The model is not clinically validated.

## Future Improvements

- Add slide-level and patient-level external validation.
- Compare additional architectures and uncertainty estimates.
- Add robust out-of-distribution detection.
- Integrate DICOM or whole-slide image support where appropriate.
- Add calibrated probabilities and demographic performance monitoring.
- Obtain prospective clinical review before any regulated use.

## Medical Disclaimer

This software is for educational and research purposes only. It is not approved for diagnosis or medical decision-making. Consult qualified healthcare professionals for medical concerns.
## License

This project is released under the MIT License. Dataset and pretrained-model licenses remain separate and must be followed independently.
