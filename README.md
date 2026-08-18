# 💎 Diamond Price Prediction & AI Chatbot

An end-to-end Machine Learning application that predicts diamond prices from their physical characteristics and provides an AI-powered chatbot for answering diamond-related questions.

The application is built using **Python, Scikit-learn, Random Forest, Streamlit, and Groq LLM**.

---

## 🚀 Project Overview

This project combines a Machine Learning regression model with an AI chatbot into a single Streamlit application.

Users can:

* Enter diamond characteristics such as carat, cut, color, clarity, depth, table, and dimensions.
* Get an estimated diamond price from the trained Machine Learning model.
* Ask diamond-related questions through the integrated AI chatbot.
* Receive conversational responses from the LLM-powered assistant.

---

## ✅ Current Progress

### Completed

* Loaded and explored the Diamonds dataset.
* Performed data cleaning and preprocessing.
* Removed unnecessary columns.
* Encoded categorical features using ordinal encoding.
* Performed feature engineering.
* Trained a Linear Regression model as a baseline.
* Evaluated the baseline model using MAE, RMSE, and R².
* Implemented a Random Forest Regressor to improve prediction performance.
* Tuned the Random Forest model.
* Saved the trained model using `joblib`.
* Built the Streamlit prediction interface.
* Integrated the trained Random Forest model with Streamlit.
* Added an AI chatbot to the Streamlit application.
* Integrated Groq LLM for chatbot responses.
* Connected the chatbot and prediction system into a single Streamlit application.

---

## 🧠 Machine Learning Pipeline

The prediction pipeline consists of:

1. Data loading
2. Data cleaning
3. Categorical feature encoding
4. Feature engineering
5. Train-test split
6. Model training
7. Model evaluation
8. Model persistence using `joblib`
9. Prediction through the Streamlit application

### Feature Engineering

Additional features were created to improve model performance, including:

* `volume`
* `depth_table_ratio`
* `length_width_ratio`
* `price_per_carat`

---

## 🤖 Machine Learning Model

### Baseline Model — Linear Regression

Linear Regression was initially implemented as a baseline model.

| Metric   |      Value |
| -------- | ---------: |
| MAE      |    ₹230.07 |
| RMSE     |   ₹1004.23 |
| R² Score | **0.8503** |

The Linear Regression model provided a useful baseline but was not sufficient for accurately capturing the complex, non-linear relationship between diamond characteristics and price.

### Final Model — Random Forest Regressor

A Random Forest Regressor was implemented to capture non-linear relationships between the input features and diamond prices.

The Random Forest model significantly outperformed the Linear Regression baseline and was therefore selected as the final prediction model.

| Model                   | Role            |
| ----------------------- | --------------- |
| Linear Regression       | Baseline model  |
| Random Forest Regressor | **Final model** |

The final trained model is saved as:

```text
rf_diamond_price.joblib
```

---

## 📊 Model Evaluation

The final Random Forest model achieved approximately:

| Metric   |     Result |
| -------- | ---------: |
| MAE      |  **~$184** |
| RMSE     |  **~$335** |
| R² Score | **0.9833** |

The model was also evaluated using **5-fold cross-validation**, achieving an average R² of approximately **0.983**, indicating stable predictive performance across different data splits.

> Note: Evaluation metrics depend on the dataset, preprocessing pipeline, and train/test split used during training.

---

## 🏗️ Project Workflow

```text
                    ┌─────────────────────┐
                    │   Diamonds Dataset  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Data Cleaning     │
                    │   & Preprocessing   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Feature Engineering │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Random Forest Model │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Price Prediction  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Streamlit Web App   │
                    └──────────┬──────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
                 ▼                           ▼
        Diamond Prediction             AI Chatbot
                 │                           │
                 │                    ┌──────▼──────┐
                 │                    │   Groq LLM  │
                 │                    └──────┬──────┘
                 │                           │
                 └─────────────┬─────────────┘
                               ▼
                        User Interface
```

---

## 🤖 AI Chatbot

The Streamlit application includes an integrated AI chatbot that allows users to ask questions related to diamonds.

The chatbot uses a **Groq-hosted LLM** to generate responses.

### Chatbot capabilities

* Answer diamond-related questions.
* Explain diamond characteristics.
* Provide information about diamond terminology.
* Maintain conversational interaction.
* Respond directly within the Streamlit application.

The chatbot and price prediction functionality are available from the same application interface.

---

## 🌐 Streamlit Application

The application provides two main functionalities:

### 💎 Diamond Price Prediction

Users provide diamond characteristics such as:

* Carat
* Cut
* Color
* Clarity
* Depth
* Table
* Length
* Width
* Height

The application performs the required preprocessing and feature engineering before passing the data to the trained Random Forest model.

### 💬 AI Chatbot

Users can ask questions about diamonds through the integrated chatbot interface.

The chatbot uses the Groq API to generate responses.

---

## 💾 Trained Model

The trained Random Forest model is stored as:

```text
rf_diamond_price.joblib
```

The model file is not included in the GitHub repository because its size exceeds GitHub's **100 MB file size limit** for regular repositories.

To reproduce the model, run the training notebook:

```text
Diamond_RandomForest_prediction.ipynb
```

This will generate the trained `.joblib` model locally.

---




> `rf_diamond_price.joblib` is generated locally and may not be included in the GitHub repository.

---

## 🛠️ Technologies Used

### Programming

* Python

### Data Science & Machine Learning

* Pandas
* NumPy
* Scikit-learn
* Joblib

### Web Application

* Streamlit

### AI

* Groq API
* Large Language Model (LLM)

### Development Tools

* Jupyter Notebook
* VS Code
* Git & GitHub

---


## 📌 Future Improvements

* Deploy the Streamlit application to Streamlit Community Cloud.
* Improve the user interface and user experience.
* Add feature importance visualization.
* Implement SHAP-based model interpretability.
* Add batch prediction using CSV uploads.
* Improve chatbot capabilities with Retrieval-Augmented Generation (RAG).
* Add input validation and error handling.
* Add screenshots and a live demo link.
* Write unit tests for preprocessing and prediction functions.
* Containerize the application using Docker.
* Further optimize the Random Forest model.

---
