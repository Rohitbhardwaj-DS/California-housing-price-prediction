# California Housing Price Prediction

## Project Overview

This project focuses on predicting median house values in California using machine learning regression algorithms.

The objective is to explore the dataset, perform data preprocessing and exploratory data analysis (EDA), compare multiple regression models, and improve prediction performance through hyperparameter tuning.

The project uses **Linear Regression, Ridge, Lasso, Random Forest, and XGBoost** to identify a suitable model for predicting house prices.

## Dataset

- **Dataset:** California Housing Prices
- **Source:** [Kaggle – California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices)
- **Target Variable:** `median_house_value`

### Features

| Feature | Description |
|---|---|
| longitude | Geographic longitude |
| latitude | Geographic latitude |
| housing_median_age | Median age of houses in a block |
| total_rooms | Total rooms within a block |
| total_bedrooms | Total bedrooms within a block |
| population | Population within a block |
| households | Number of households within a block |
| median_income | Median household income |
| ocean_proximity | Location relative to the ocean |

**Target:** `median_house_value` – Median house value for households within a block, measured in US dollars.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- KaggleHub

## Project Workflow

### 1. Data Loading and Cleaning

- Downloaded the dataset using KaggleHub.
- Inspected dataset structure and data types.
- Checked for missing values.
- Removed rows containing missing values.
- Separated numerical and categorical features.

### 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand the dataset and its characteristics.

- Analyzed numerical features using descriptive statistics.
- Visualized the target variable distribution.
- Examined outliers using boxplots.
- Analyzed correlations between numerical features using a correlation heatmap.
- Investigated the distribution of median house values.

### 3. Data Preprocessing

Separated the dataset into independent variables (`X`) and target variable (`y`).

Used an 80:20 train-test split with `random_state=42`.

Implemented preprocessing using Scikit-learn pipelines and `ColumnTransformer`.

**Numerical Features:**
- Missing value imputation using median.
- Feature scaling using StandardScaler.

**Categorical Features:**
- Missing value imputation using the most frequent value.
- One-Hot Encoding.
- Used `handle_unknown='ignore'` to handle unseen categories.

### 4. Baseline Model

Built a Linear Regression model as the baseline to establish an initial performance benchmark.

Evaluated the baseline model on both training and testing data using:

- RMSE
- MAE
- R² Score

### 5. Model Comparison Using Cross-Validation

Compared five regression algorithms using 5-fold cross-validation with shuffled KFold splits.

Models evaluated:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Random Forest Regressor
5. XGBoost Regressor

Evaluation metrics:

- **RMSE:** Measures the square root of average squared prediction errors. Lower is better.
- **MAE:** Measures the average absolute prediction error. Lower is better.
- **R² Score:** Measures the proportion of variance explained by the model. Higher is generally better.

### Model Comparison Results

| Model | CV RMSE | CV MAE | CV R² |
|---|---:|---:|---:|
| XGBoost | 47,780.63 | 31,503.93 | 0.8274 |
| Random Forest | 49,010.43 | 32,087.63 | 0.8184 |
| Linear Regression | 68,718.95 | 49,636.99 | 0.6429 |
| Lasso | 68,720.22 | 49,638.52 | 0.6429 |
| Ridge | 68,731.87 | 49,645.63 | 0.6428 |

**Observation:** XGBoost achieved the best cross-validation performance among the evaluated models, followed closely by Random Forest.

### 6. Hyperparameter Tuning

Selected XGBoost for further optimization based on the model comparison results.

Used `RandomizedSearchCV` with 5-fold cross-validation to search for better hyperparameter combinations.

Hyperparameters explored:

- `n_estimators`
- `max_depth`
- `learning_rate`
- `subsample`
- `colsample_bytree`

Used negative RMSE as the scoring metric during hyperparameter optimization.

### 7. Final Model Evaluation

Evaluated the tuned XGBoost model on the test dataset.

| Metric | Tuned XGBoost |
|---|---:|
| Test RMSE | 45,692.86 |
| Test MAE | 29,659.08 |
| Test R² | 0.8473 |

**Interpretation:**

- The model achieved an R² score of approximately 0.8473 on the test set.
- The MAE indicates an average absolute prediction error of approximately $29,659.
- The RMSE is approximately $45,693, with larger prediction errors receiving greater weight.

The baseline XGBoost cross-validation results and tuned XGBoost test results are reported separately because they were calculated using different evaluation procedures.

## Key Findings

- XGBoost performed better than the other evaluated regression models in cross-validation.
- Random Forest also delivered competitive performance.
- The tree-based ensemble models outperformed the linear regression models on the selected evaluation metrics.
- Hyperparameter tuning produced promising test-set performance for XGBoost.

## Limitations

- The model's performance depends on the quality and characteristics of the available dataset.
- The dataset contains aggregated housing information at the block-group level rather than individual property-level details.
- The target variable has an upper-value limitation in the commonly distributed California Housing dataset, which may affect predictions for high-value properties.
- The model may not generalize equally well to other locations or housing markets.

## Conclusion

This project provided practical experience in building an end-to-end regression workflow, from data exploration and preprocessing to model comparison and hyperparameter optimization.

Through 5-fold cross-validation, XGBoost was selected as the best-performing model among the evaluated algorithms. Further optimization using RandomizedSearchCV resulted in a test R² score of 0.8473.

The project demonstrates the application of machine learning techniques to a real-world regression problem.

## How to Run the Project

1. Clone this repository:

   ```bash
   git clone YOUR_GITHUB_REPOSITORY_URL
   ```

2. Navigate to the project directory:

   ```bash
   cd california-housing-price-prediction
   ```

3. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost kagglehub
   ```

4. Open the notebook in Google Colab or Jupyter Notebook.

5. Run the cells sequentially to download the dataset, perform analysis, train models, and evaluate results.

---

**Project:** California Housing Price Prediction  
**Task:** Regression  
**Best Model:** Tuned XGBoost Regressor  
**Evaluation:** RMSE, MAE, R² Score
