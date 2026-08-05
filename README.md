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


## 🔄 Model Improvement

After evaluating the initial **Linear Regression** model, its predictive performance was found to be insufficient for accurately estimating diamond prices. Since the relationship between a diamond's characteristics and its price is highly non-linear, a **Random Forest Regressor** was implemented as an alternative model.

The Random Forest model significantly outperformed the Linear Regression model, achieving much better prediction accuracy and overall evaluation metrics. Therefore, the Random Forest model was selected as the final model for the application.

---

## 📊 Model Comparison

| Model                   | Status                                                                               |
| ----------------------- | ------------------------------------------------------------------------------------ |
| Linear Regression       | Baseline model with relatively low predictive performance.                           |
| Random Forest Regressor | Final selected model due to substantially higher accuracy and better generalization. |

---

## 💾 Trained Model

The application uses a trained **Random Forest Regressor** saved as a `.joblib` file for inference in the Streamlit application.

> **Note:** The trained `.joblib` file is **not included in this GitHub repository** because its size exceeds GitHub's **100 MB maximum file size limit** for regular repositories.

To reproduce the model, run the training notebook (`Diamond_RandomForest_prediction.ipynb`) or the corresponding training script. This will generate the `.joblib` file locally, which can then be used with the Streamlit application.


  
### 📌 Next Steps

- Deploy the Streamlit application to Streamlit Community Cloud
- Improve the user interface and user experience
- Add feature importance and model interpretability (SHAP)
- Implement batch prediction using CSV uploads
- Integrate an AI chatbot to explain predictions and answer diamond-related queries
- Optimize the Random Forest model through further hyperparameter tuning
- Add input validation and error handling in the application
- Include screenshots and a live demo link in the README
- Write unit tests for preprocessing and prediction functions
- Containerize the application using Docker for easier deployment

## Project Structure

```
.
## Project Structure

```text
Diamond-Price-Prediction/
│
├── Data_cleaning.ipynb              # Data cleaning and preprocessing
├── Price_prediction.ipynb           # Model training and evaluation
├── streamlit_app.py                 # Streamlit prediction app
├── rf_diamond_price.joblib          # Trained Random Forest model
├── requirements.txt                 # Project dependencies
├── README.md

```
          Overall Architecture

                    User
                      │
        ┌─────────────┴─────────────┐
        │                           │
        ▼                           ▼
 Diamond Input                 Chat Question
        │                           │
        ▼                           ▼
 Ordinal Encoding             Conversation History
        │                           │
        ▼                           ▼
 Feature Engineering          Groq API
        │                           │
        ▼                           ▼
 Random Forest               LLM Response
        │                           │
        └─────────────┬─────────────┘
                      ▼
              Streamlit Interface