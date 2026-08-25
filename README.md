# Diabetes Prediction Using Regression and Ensemble Techniques

This machine learning project predicts diabetes progression using the standard diabetes dataset from scikit-learn. It implements baseline Linear Regression, explores L1/L2 regularization via Ridge and Lasso, and evaluates a RandomForestRegressor baseline.

## Project Structure
- `diabetes_analysis.ipynb`: Complete Jupyter Notebook containing data pipeline, cross-validation, and model assessment.
- `requirements.txt`: Execution dependencies list.

## Implementation Details
The codebase is developed cleanly to execute:
1. Data ingestion and preprocessing using Pandas and Numpy.
2. Exploratory Data Analysis with Seaborn and Matplotlib.
3. Feature analysis split across Train/Test distribution.
4. Linear Regression validation utilizing Cross-Validation MSE metrics.
5. Hyperparameter optimization via GridSearchCV for Ridge, Lasso, and RandomForest architectures.

## Key Metrics Obtained
- **Linear Regression:** Baseline Mean MSE of `-2993.08` (RMSE: `54.71`)
- **Ridge Regression:** Optimal configuration at alpha `0.001` with Best score `-2993.06`
- **Lasso Regression:** R2 Score of `0.5104` on test execution partition
- **RandomForest Regressor:** Test partition R2 Score of `0.4976` (GridSearch parameters optimized)

## Local Setup
1. Standard installation: `pip install -r requirements.txt`
2. Execution environment setup: Open and run all phases sequentially inside the workspace notebook.
