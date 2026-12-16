# StrideSense — Daphnet Freezing of Gait Detection

StrideSense is a Streamlit-based research demonstration for analyzing recorded gait sensor data and identifying windows that the trained machine-learning model classifies as Freezing of Gait (FoG) or normal walking.

## Project overview

The application is built around the Daphnet Freezing of Gait dataset and uses wearable accelerometer recordings from three body locations:

- Ankle
- Thigh
- Trunk

Each location provides X, Y, and Z acceleration channels, giving nine sensor features in the raw recording.

## How it works

1. Upload a supported gait recording (`.txt` or `.csv`) through the Streamlit interface.
2. The app reads the sensor channels and divides the recording into overlapping windows.
3. For each window, the app calculates statistical features.
4. The saved Random Forest model predicts the class for each window.
5. The dashboard displays the resulting analysis and allows the results table to be downloaded as a CSV file.

### Window configuration

- Window size: 128 samples
- Step size: 64 samples
- Overlap: 50%

The app's feature extraction and label mapping must match the preprocessing and class encoding used when the model was trained. Confirm these against the training notebook before relying on the predictions.

## Repository files

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard, data processing, and prediction workflow |
| `requirements.txt` | Python package dependencies |
| `gait_model_bundle.pkl.gz` | Gzip-compressed trained model bundle |
| `README.md` | Project documentation |

## Run locally

Use Python 3.9 or later.

1. Clone or download this repository.
2. Open a terminal in the project directory.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Ensure `gait_model_bundle.pkl.gz` is in the same directory as `app.py`.
5. Start the app:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `gait_model_bundle.pkl.gz` to the root of your GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Select the `main` branch and set the main file path to `app.py`.
4. Deploy the app.

The model filename and location must match the path expected by `app.py`. If the model file is not present, the app may show its interface but cannot perform model predictions.

## Input data

The app is intended for Daphnet-style recordings containing a time column, nine accelerometer channels, and a label column. Use recordings with the column layout and formatting expected by `app.py`.

## Important limitations

- This is an educational and research demonstration, not a medical device.
- It does not diagnose Parkinson's disease or provide medical advice.
- The current workflow analyzes uploaded recordings; it does not perform live, real-time wearable detection.
- Prediction quality depends on the trained model, the original training preprocessing, correct feature ordering, and correct class-label mapping.
- Do not interpret the dashboard output as a clinical assessment.

## Acknowledgement

This project uses the Daphnet Freezing of Gait dataset for academic experimentation. Refer to the dataset's original documentation and publication for citation and usage terms.
