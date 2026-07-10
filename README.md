# 🚀 SkillForge AI

## AI-Powered Employee Attrition Prediction System

SkillForge AI is an end-to-end Machine Learning and Generative AI project that predicts whether an employee is likely to change jobs based on demographic, educational, and professional information. The system combines predictive analytics with AI-generated HR recommendations using Google's Gemini API.

---

## 📌 Project Overview

This project helps HR teams identify employees who are likely to change jobs and provides intelligent HR recommendations.

The project consists of four parts:

- Part 1 – Data Preparation & Exploratory Data Analysis
- Part 2 – Machine Learning Model Development
- Part 3 – Gemini AI Integration
- Part 4 – Streamlit Dashboard

---

## 🎯 Objectives

- Predict employee job change.
- Compare multiple machine learning models.
- Select the best-performing model.
- Generate AI-based HR recommendations.
- Deploy an interactive Streamlit application.

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Streamlit
- Google Gemini API
- JSON Schema
- Tenacity

---

## 📂 Project Structure

```text
SkillForge-AI
│
├── assets/
├── data/
├── models/
├── notebooks/
├── outputs/
├── part1/
├── part2/
├── part3/
├── part4/
├── src/
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 🤖 Machine Learning Models

- Logistic Regression
- Decision Tree
- Random Forest
- Tuned Random Forest
- Gradient Boosting (Best Model)
- Ridge Regression
- Linear Regression

### Best Model

Gradient Boosting

- Accuracy: **78.68%**
- ROC-AUC: **79.85%**

---

## 💻 Streamlit Dashboard

Features include:

- Employee Information Form
- Job Change Prediction
- Prediction Probability
- AI HR Recommendation
- Feature Importance
- Confusion Matrix

---

## ▶️ Run the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run part4/app.py
```

For Gemini integration, create:

```text
part3/.env
```

Add your API key:

```text
GEMINI_API_KEY=YOUR_API_KEY
```

---

## 👨‍💻 Developer

**Asjath Ahamed**

Bachelor of Computer Applications (BCA)

2026

---

## 📄 License

This project is developed for academic purposes.