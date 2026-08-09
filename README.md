# 🧠 Smart MCQ Solver

A machine-learning based web application that predicts and ranks the most likely correct answer for a five-option multiple-choice question.

The project was developed for a Kaggle MCQ-solving competition and deployed as an interactive Streamlit application.

## 🚀 Live Application

**Try the deployed application:**

https://smart-mcq-solver-23f1002926.streamlit.app/

---

## 📌 Project Overview

The objective of this project is to predict the correct option for a multiple-choice question given:

- A question/prompt
- Five possible answer options:
  - A
  - B
  - C
  - D
  - E

Instead of relying on a single classifier, the final system combines three complementary prediction approaches:

1. TF-IDF + Logistic Regression
2. Pairwise TF-IDF + Logistic Regression
3. Cross-Encoder

Their predictions are combined into a weighted ensemble that produces a ranked list of the five answer options.

The deployed application displays:

- The predicted answer
- Confidence score
- Top-3 predictions
- Individual model scores

---

## 🏗️ Model Architecture

The final prediction pipeline is:

```text
                   User Input
                       │
                       ▼
             Question + Options A-E
                       │
                       ▼
                 Preprocessing
                       │
          ┌────────────┼────────────┐
          │            │            │
          ▼            ▼            ▼
       TF-IDF       Pairwise     Cross-Encoder
          +             +             │
   Logistic Regression Logistic Regression
          │            │            │
          │            │            │
         10%          80%           10%
          │            │            │
          └────────────┼────────────┘
                       │
                       ▼
                Final Ensemble
                       │
                       ▼
              Ranked A-E Options
                       │
                       ▼
                   Top 3
