# 💎 Diamond Price Prediction

A Machine Learning project that predicts diamond prices from their physical characteristics using a trained model and a Streamlit web application.

## 🚧 Current Progress

### ✅ Completed

- Project setup
- Loaded the Diamonds dataset
- Performed data cleaning and preprocessing
- Created a dedicated `data_cleaning.py` script
- Trained a Linear Regression model
- Saved the trained model for future use

### 🔄 In Progress

- Building the Streamlit user interface
- Connecting the trained model with the web app
- Testing predictions

- ## 📊 Model Performance

  1.  The Linear Regression model was evaluated using three standard regression metrics:

  | Metric | Value |
  |--------|-------:|
  | **MAE (Mean Absolute Error)** | ₹230.07 |
  | **RMSE (Root Mean Squared Error)** | ₹1004.23 |
  | **R² Score (Coefficient of Determination)** | **0.8503** |

  ### 📈 What These Metrics Mean

  - **MAE (Mean Absolute Error):**
    - Measures the average absolute difference between the predicted and actual diamond prices.
    - Lower MAE indicates more accurate predictions.
    - An MAE of **₹230.07** means the model's predictions are, on average, about ₹230 away from the actual price.

  - **RMSE (Root Mean Squared Error):**
    - Measures the average prediction error while giving more weight to larger errors.
    - Lower RMSE indicates fewer large prediction mistakes.
    - An RMSE of **₹1004.23** suggests that some predictions have larger deviations from the actual values.

  - **R² Score (Coefficient of Determination):**
    - Indicates how well the model explains the variation in the target variable.
    - Values range from **0 to 1**, where a higher value indicates a better fit.
    - An **R² score of 0.8503** means the model explains approximately **85.03%** of the variation in diamond prices.


  2. Random Forest Regressor ✅

  The final model used for deployment.

  Hyperparameters
  n_estimators = 252
  max_depth = None
  max_features = None
  Performance
  Metric	Score
  MAE	183.69
  RMSE	334.94
  R² Score	0.9833

  The Random Forest model significantly outperformed Linear Regression by capturing non-linear interactions between features.

  📈 Model Evaluation Metrics
  Mean Absolute Error (MAE)

  Average prediction error measured in dollars.

  Lower is better.

  Root Mean Squared Error (RMSE)

  Measures prediction error while penalizing large mistakes.

  Lower is better.

  R² Score

  Measures how well the model explains the variance in the target variable.

  1.0 → Perfect prediction
  0.0 → Poor prediction

  The Random Forest model achieved an R² Score of 0.9833, indicating excellent predictive performance.

💻

### 📌 Next Steps

- Improve model performance
- Add model evaluation metrics
- Deploy the application
- Update documentation

## Project Structure

```
.
├── data_cleaning.py
├── linear_regression.py
├── app.py (in progress)
├── README.md
```
