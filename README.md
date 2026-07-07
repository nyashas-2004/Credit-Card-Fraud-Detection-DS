# Credit Card Fraud Detection using Machine Learning

A machine learning project to detect fraudulent credit card transactions on a highly imbalanced dataset, comparing 5 classification algorithms and evaluating them with metrics suited for imbalanced data.

## 📌 Problem Statement

Credit card fraud is one of the leading threats in the financial industry. With billions of transactions happening daily, manually identifying fraud is impossible. This project analyzes patterns in fraudulent vs. normal transactions, handles extreme class imbalance, and builds ML models capable of flagging fraud with high recall and precision.

## 📊 Dataset

- **Source:** [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions, 30 anonymized features (`Time`, `V1`–`V28`, `Amount`) + `Class` (0 = Normal, 1 = Fraud)
- Highly imbalanced: 99.83% normal vs 0.17% fraud

> The dataset (`creditcard.csv`) is not included in this repo due to its size. Download it from the Kaggle link above and place it in the project folder before running the notebook.

## ⚙️ Workflow

1. **EDA** – class distribution, amount/time distributions, correlation heatmap, top features correlated with fraud
2. **Preprocessing** – handled missing values, feature scaling with `StandardScaler`
3. **Class Imbalance Handling** – oversampling with **SMOTE**
4. **Dimensionality Reduction** – PCA for 2D visualization of fraud vs. normal clusters
5. **Model Training** – 5 classifiers trained and compared:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - K-Nearest Neighbors
   - XGBoost
6. **Evaluation** – Accuracy, Precision, Recall, F1 Score, ROC-AUC, 5-fold Stratified Cross-Validation
7. **Visualization** – Confusion Matrix, ROC Curves, Precision-Recall Curves, Feature Importance
8. **Custom Prediction** – manual input section to test the model on custom transaction values

## 🏆 Results

XGBoost delivered the strongest overall performance across Accuracy, F1 Score, and ROC-AUC among the 5 models tested. Full metric comparison is available in the notebook.

## 🛠️ Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- imbalanced-learn (SMOTE)
- Matplotlib, Seaborn

## 🚀 How to Run

```bash
git clone https://github.com/nyashas-2004/Credit-Card-Fraud-Detection-ML.git
cd Credit-Card-Fraud-Detection-ML
pip install -r requirements.txt
```

1. Download `creditcard.csv` from the [Kaggle link](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) above
2. Place it in the project folder
3. Open `Creditcard_fraud_detection.ipynb` in Jupyter Notebook or Google Colab and run all cells

## 📁 Repository Structure

```
├── Creditcard_fraud_detection.ipynb    # Main notebook
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
└── .gitignore
```

## 👤 Author

**Yashas** – Data Science Enthusiast
[GitHub](https://github.com/nyashas-2004)
