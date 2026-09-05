````markdown
# Telecom Churn — ML & Agentic AI

A reproducible telecom customer churn prediction and retention strategy project combining **machine learning** with **agentic AI decision-making**.

## Overview

The project has two stages:

1. Train and compare five ML models for customer churn prediction.
2. Use the selected model's churn probabilities to evaluate three retention strategies based on economic reward.

**Pipeline:**

Customer Data → Preprocessing → 5 ML Models → Best Model → Churn Probability → 3 Retention Agents → Economic Comparison

## Machine Learning

Five models are evaluated on the same stratified 80/20 train-test split:

- Logistic Regression
- Decision Tree
- Random Forest
- SVM (RBF)
- MLP Neural Network

**Primary metric:** F1-score, because churn is a minority class.

### ML Results

| Model               | Accuracy | Precision | Recall |         F1 |    ROC-AUC |
| ------------------- | -------: | --------: | -----: | ---------: | ---------: |
| Logistic Regression |   0.8062 |    0.6593 | 0.5588 | **0.6049** |     0.8422 |
| MLP Neural Network  |   0.7956 |    0.6335 | 0.5455 |     0.5862 | **0.8424** |
| Random Forest       |   0.7942 |    0.6409 | 0.5107 |     0.5685 |     0.8267 |
| SVM (RBF)           |   0.7913 |    0.6460 | 0.4733 |     0.5463 |     0.7955 |
| Decision Tree       |   0.7324 |    0.4959 | 0.4893 |     0.4926 |     0.6565 |

**Selected ML model:** Logistic Regression, based on the highest test F1-score and consistent cross-validation performance.

## Agentic AI

The selected Logistic Regression model generates churn probabilities for the held-out test customers.

Three distinct retention strategies are evaluated:

- **Rule-Based Agent** — assigns discount levels using predefined churn-risk bands.
- **Optimization Agent** — searches available discount levels and selects the one maximizing expected economic reward.
- **Contextual Bandit** — uses Thompson Sampling to learn discount choices through stochastic feedback across risk bands.

### Agent Results

| Agent             | Avg Reward / Customer | Retention Rate | Avg Discount Cost | Avg Discount |
| ----------------- | --------------------: | -------------: | ----------------: | -----------: |
| Contextual Bandit |                230.16 |     **79.81%** |             74.29 |       17.82% |
| Optimization      |            **267.75** |         75.76% |         **15.74** |    **1.99%** |
| Rule-Based        |                264.52 |         77.10% |             28.70 |        3.73% |

**Selected retention strategy:** Optimization Agent, based on the highest average economic reward per customer.

> Agentic retention results are simulator-based because the dataset does not contain historical discount-to-retention outcomes. The same documented stochastic response simulator is used as the ground truth for agent evaluation.

## Architecture

```text
                    main.py
                       │
              ┌────────┴────────┐
              │                 │
        ML Pipeline       Agentic Pipeline
              │                 │
       preprocess.py      discount_agent.py
       ml_models.py       agentic_ai_models.py
       train_models.py    evaluate_agents.py
       cross_validation.py visualize_agents.py
       feature_analysis.py
       visualize_results.py
              │                 │
              └────────┬────────┘
                       │
                   results/
                       │
             ┌─────────┼─────────┐
             │         │         │
           models  predictions  figures
                       │
                    agentic
```
````

## Project Structure

```text
Telecom_Churn_Agentic_AI/
│
├── data/
│   └── raw/
│       └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── src/
│   ├── preprocess.py
│   ├── ml_models.py
│   ├── train_models.py
│   ├── cross_validation.py
│   ├── feature_analysis.py
│   ├── visualize_results.py
│   ├── discount_agent.py
│   ├── agentic_ai_models.py
│   ├── evaluate_agents.py
│   └── visualize_agents.py
│
├── results/
│   ├── models/
│   ├── predictions/
│   ├── figures/
│   └── agentic/
│
├── main.py
├── testing.py
├── app.py
├── requirements.txt
└── .gitignore
```

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the complete pipeline

```bash
python main.py
```

This trains the ML models, performs cross-validation and feature analysis, generates churn probabilities, evaluates the three agents, and creates the result visualizations.

### 3. Run tests

```bash
python testing.py
```

### 4. Launch the Streamlit application

```bash
streamlit run app.py
```

The application provides:

- ML model comparison
- Feature analysis
- Confusion matrices
- ROC curves
- Agent comparison
- Bandit learning visualization
- Discount distributions
- Generated result artifacts

## Results

All generated artifacts are retained in `results/` so the project can be inspected directly from the repository without running the application.

## Limitations

- The retention response function is synthetic and not learned from historical offer-response data.
- CLV is represented by a heuristic proxy rather than a fitted lifetime-value model.
- Agentic results should not be interpreted as real-world retention performance.
- Real customer offer/retention data would be required for production deployment.

## Tech Stack

**Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Joblib · Streamlit**

```

This is the version I recommend committing: **compact enough for GitHub, but complete enough for an interviewer to understand the project without opening every source file.**
```
