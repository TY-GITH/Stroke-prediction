# Stroke Risk Prediction — Clinical ML Pipeline
> Comparing Logistic Regression, KNN, Random Forest, and SVM for early stroke detection with SMOTE balancing

---

## Overview

Stroke is one of the leading causes of death and disability worldwide. Early identification of high-risk patients enables timely preventive intervention — but doing so reliably requires handling real-world data challenges like class imbalance and mixed feature types.

This project builds and compares four ML classification models for stroke risk prediction using demographic, lifestyle, and clinical data. A core focus is **responsible handling of imbalanced medical data** using SMOTE, ensuring the models are not biased toward predicting the majority (no stroke) class — which would be dangerous in a clinical setting.


---

## Dataset

**Healthcare Dataset — Stroke Prediction (Kaggle)**

5,110 patient records with 10 clinical and demographic features:

| Feature | Description |
|---------|-------------|
| age | Patient age |
| gender | Male / Female / Other |
| hypertension | History of hypertension (1 = yes, 0 = no) |
| heart_disease | History of heart disease (1 = yes, 0 = no) |
| ever_married | Marital status (Yes / No) |
| work_type | Employment type (Private, Self-employed, Govt, etc.) |
| Residence_type | Urban / Rural |
| avg_glucose_level | Average blood glucose level (mg/dL) |
| bmi | Body mass index |
| smoking_status | Never smoked / Formerly smoked / Smokes / Unknown |
| **stroke** | **Target — stroke occurred (1 = yes, 0 = no)** |

Source: [Kaggle — Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

---

## Models Implemented

| Model | Test Accuracy | Mean CV Accuracy |
|-------|--------------|-----------------|
| Random Forest | 97.2% | 97.2% |
| K-Nearest Neighbors | 96.4% | 88.8% |
| Logistic Regression | 95.4% | 95.9% |
| Support Vector Machine | 95.3% | 96.1% |

---

## Key Features

**Class imbalance handling** — The original dataset is heavily imbalanced (only ~5% of patients had a stroke). SMOTE was applied to oversample the minority class, producing a balanced training set of 9,722 samples. This is critical in clinical ML — a model that simply predicts "no stroke" for everyone would achieve 95% accuracy but be clinically useless.

**Preprocessing pipeline:**
- Missing BMI values imputed with column mean
- Categorical variables encoded using One-Hot Encoding (gender, work type, smoking status, etc.)
- Features scaled using RobustScaler — chosen for its resilience to outliers in clinical data
- SMOTE applied after encoding to generate synthetic minority samples

**Rigorous evaluation** — Each model assessed using:
- Classification report (precision, recall, F1-score per class)
- Confusion matrix
- ROC curve and AUC score
- 5-fold stratified cross-validation

**Exploratory Data Analysis** — Countplots, histograms, pairplots, and a correlation heatmap to understand feature relationships and distributions before modelling.

---

## Project Structure

```
stroke-risk-prediction/
│
├── stroke_prediction.ipynb      # Main notebook — EDA, preprocessing, models, evaluation
├── healthcare_df.csv            # Dataset (sourced from Kaggle)
├── README.md                    # Project documentation
```

---

## How to Run

1. Clone the repository:
```bash
git clone https://github.com/TY-GITH/stroke-risk-prediction.git
cd stroke-risk-prediction
```

2. Install dependencies:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn
```

3. Open the notebook:
```bash
jupyter notebook stroke_prediction.ipynb
```

Run all cells top to bottom. EDA visualisations appear first, followed by preprocessing, model training, and evaluation sections clearly labelled throughout.

---

## Results Summary

**Random Forest** was the strongest overall performer with 97.2% test accuracy and the most consistent cross-validation scores — making it the recommended model for this task.

**SVM and Logistic Regression** showed strong, consistent cross-validation performance (96.1% and 95.9% respectively), indicating good generalisation to unseen data.

**KNN** achieved competitive test accuracy (96.4%) but showed a larger gap between test and cross-validation performance, suggesting it is more sensitive to the specific train/test split.

The bar chart comparison in the notebook visualises mean CV accuracy and standard deviation across all four models.

---

## Technologies Used

- **Python 3**
- **Scikit-learn** — model training, cross-validation, classification reports, ROC curves, RobustScaler
- **imbalanced-learn** — SMOTE implementation
- **Pandas / NumPy** — data processing, missing value handling
- **Matplotlib / Seaborn** — EDA visualisations, confusion matrices, ROC curves

---

## Key Takeaways

- SMOTE is essential for imbalanced clinical datasets — without it, models optimise for accuracy at the expense of recall on the minority (stroke) class, which is the clinically critical class
- Random Forest consistently outperformed other models in both accuracy and cross-validation stability
- One-Hot Encoding was preferred over Label Encoding for categorical variables to avoid introducing false ordinal relationships
- RobustScaler was chosen over StandardScaler due to outliers in glucose level and BMI distributions

---

## AI Ethics Consideration

In clinical prediction tasks, **false negatives carry greater risk than false positives** — missing a high-risk stroke patient is more harmful than over-flagging a low-risk one. This informed the decision to prioritise recall for the positive (stroke) class when evaluating models, rather than optimising purely for overall accuracy.

---

## Future Improvements

- Add SHAP explainability to identify which features most influence individual stroke risk predictions
- Test XGBoost and LightGBM — gradient boosting methods that may outperform Random Forest on this dataset
- Build a simple web-based risk calculator using Flask or Streamlit
- Investigate the "Unknown" smoking status category more carefully — it may introduce noise into the model

---

## Author

**Omotoyosi Ogunmola**  
MSc Artificial Intelligence with Advanced Practice (Distinction) — Teesside University  
[GitHub](https://github.com/TY-GITH) · [LinkedIn](https://linkedin.com/in/omotoyosi-o-74835722a)
