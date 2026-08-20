# Student Performance Prediction Using Machine Learning

**Project by Adarsh Singh**

This notebook loads the Student Performance Dataset directly from Kaggle using KaggleHub, performs exploratory data analysis and preprocessing, trains and compares machine learning regression models, and saves the best-performing model for predicting a student's final grade.

## Overview

The goal of this project is to predict a student's final grade (`G3`) based on demographic, social, and academic features, using two regression approaches: Linear Regression and Random Forest Regression. The better-performing model (by R² score) is selected and exported as a reusable pipeline.

## Dataset

- **Source:** Kaggle — [`devansodariya/student-performance-data`](https://www.kaggle.com/datasets/devansodariya/student-performance-data)
- **Loaded via:** [KaggleHub](https://github.com/Kaggle/kagglehub) (`kagglehub.load_dataset`)
- **Target variable:** `G3` (final grade)

## Requirements

Install the required packages before running the notebook:

```bash
pip install kagglehub[pandas-datasets] pandas numpy matplotlib seaborn scikit-learn joblib
```

> Note: A valid Kaggle account/API access may be required for `kagglehub` to download the dataset.

## Workflow

1. **Install & import libraries** — pandas, numpy, matplotlib, seaborn, scikit-learn, joblib, kagglehub.
2. **Load the dataset** directly from Kaggle using `KaggleDatasetAdapter.PANDAS`.
3. **Explore the data** — column names, data types, and summary statistics.
4. **Clean the data** — check for missing values and duplicate rows (duplicates are dropped if found).
5. **Identify the target column** (`G3`), with a validation check that it exists in the dataset.
6. **Exploratory Data Analysis (EDA)**:
   - Distribution of final grades
   - `G2` vs `G3` scatter plot
   - Study time vs final grade boxplot
   - Absences vs final grade scatter plot
   - Correlation heatmap of numeric features
7. **Feature engineering** — split features into numerical and categorical columns.
8. **Preprocessing pipeline**:
   - Numerical: median imputation + standard scaling
   - Categorical: most-frequent imputation + one-hot encoding
9. **Train/test split** (80/20, `random_state=42`).
10. **Model training**:
    - Linear Regression
    - Random Forest Regression (`n_estimators=200`)
11. **Model evaluation** — MAE, RMSE, and R² score for each model, with a side-by-side comparison table and bar chart.
12. **Actual vs. predicted analysis** — comparison table and scatter plot of predicted vs. actual grades.
13. **Model selection & export** — the model with the higher R² score is saved to disk.

## Output

The best-performing model (based on R² score) is saved as:

```
student_performance_prediction_model.pkl
```

This is a full scikit-learn `Pipeline` (preprocessing + model), so it can be loaded and used directly on new raw data:

```python
import joblib

model = joblib.load("student_performance_prediction_model.pkl")
predictions = model.predict(new_data)
```

## Evaluation Metrics

Both models are compared using:

- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **R² Score** (coefficient of determination)

## Conclusion

The Student Performance Prediction project was developed using machine learning regression techniques. The dataset is loaded directly from Kaggle using KaggleHub. The data is analyzed and preprocessed before training Linear Regression and Random Forest Regression models. Model performance is evaluated using MAE, RMSE, and R² Score, and the better-performing model is selected as the final model.

## How to Run

1. Open `Student_Performance_Prediction_KaggleHub_Adarsh_Singh.ipynb` in Jupyter Notebook / JupyterLab / Google Colab.
2. Run the cells sequentially from top to bottom.
3. Ensure Kaggle authentication is configured if prompted by `kagglehub`.
4. The trained model file will be generated in the working directory after the final cell runs.
