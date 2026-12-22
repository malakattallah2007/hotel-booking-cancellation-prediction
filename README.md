# Hotel Booking Cancellation Prediction

This university project compares Logistic Regression, Random Forest, and XGBoost for predicting hotel booking cancellations. The positive label includes both cancellations and no-shows. The goal is to help hotel staff identify bookings that may need a follow-up before arrival.

## Setup

Run these commands in PowerShell from the repository root with Python 3.13 installed.

    py -3.13 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Open the repository in VS Code with the Python and Jupyter extensions. Open a notebook, select `.venv\Scripts\python.exe` as its kernel, and run the cells from top to bottom. Use the `notebooks` directory as the notebook working directory so the relative data paths in the cleaning, Logistic Regression, and Random Forest notebooks resolve.

## Data

The [original study](https://doi.org/10.1016/j.dib.2018.11.126) describes anonymized booking records from a resort hotel and a city hotel in Portugal. Scheduled arrivals range from July 2015 to August 2017. The combined format is documented by the [Hotel Booking Demand dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand).

- [Raw bookings](data/raw/hotel_bookings.csv) contains 119,390 records and 32 columns.
- [Cleaned bookings](data/processed/hotel_clean.csv) contains 86,946 records and 30 columns. The positive label accounts for 27.30% of the cleaned data.

## Notebook order

| Notebook | Purpose |
| --- | --- |
| [01 Cleaning](notebooks/01_cleaning.ipynb) | Documents data quality checks and writes the cleaned CSV. |
| [05 EDA](notebooks/05_EDA.ipynb) | Profiles the data and compares cancellation rates by hotel, lead time, deposit type, market segment, and arrival month. |
| [02 Preprocessing and Logistic Regression](notebooks/02_preprocessing_lr.ipynb) | Builds the preprocessing pipeline and evaluates Logistic Regression with and without the engineered features. |
| [03 Random Forest](notebooks/03_random_forest.ipynb) | Builds, tunes, and evaluates Random Forest. |
| [04 XGBoost, comparison, and SHAP](notebooks/04_xgboost_comparison_shap_final.ipynb) | Tunes XGBoost, compares the models, and explains their predictions. Its last code cell saves and reloads the current candidate pipeline. |

The cleaned CSV is included, so you can run the EDA and model notebooks directly. Run the cleaning notebook first if you need to regenerate the CSV. 
## Results

All three models use the same time-based split (cutoff 2017-05-02, 69,445 training and 17,501 test bookings) and scikit-learn 1.7.2.

| Model | CV F1 | Test F1 | Test precision | Test recall | Test ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.5564 | 0.6494 | 0.5674 | 0.7591 | 0.8019 |
| Random Forest | 0.5325 | 0.6574 | 0.6210 | 0.6982 | 0.8250 |
| XGBoost | 0.5453 | 0.6119 | 0.6698 | 0.5633 | 0.8261 |

Logistic Regression was selected because it has the highest mean validation F1. Its test F1 is close to Random Forest, so the ranking of the top two is not clear-cut. Scores use the default 0.5 threshold and one split. The test period has a higher cancellation rate (34.5%) than the training period (25.5%).
## Run the app

    python -m streamlit run app.py

The app loads `models/task5_booking_pipeline.joblib`. Running the last cell of notebook 04 overwrites this file.
