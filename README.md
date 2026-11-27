# 🤖 Predictive Modeling Using Machine Learning

Customer churn ko predict karne wala machine learning project — Logistic Regression, Decision Tree, aur Random Forest models compare karke.

## 📌 Project Overview
Is project mein ek customer dataset use karke ye predict kiya gaya hai ki customer churn (company chhod) karega ya nahi:
- Data preprocessing (encoding categorical features, scaling)
- 3 alag-alag algorithms train karna: Logistic Regression, Decision Tree, Random Forest
- Models ko test data par evaluate karna (accuracy, precision, recall, F1-score)
- Confusion matrices aur ROC curves se performance visualize karna

## 📂 Folder Structure
```
predictive-modeling-project/
│
├── data/
│   └── customer_churn.csv        # dataset (800 customers)
│
├── outputs/
│   ├── model_comparison.csv      # accuracy/precision/recall/f1 table
│   ├── dashboard.png             # 6-panel visual dashboard
│   └── summary_report.txt        # text summary of results
│
├── predictive_modeling.py        # main script
└── README.md
```

## 🔑 Key Features
- Apply karta hai: Linear/Logistic Regression, Decision Tree, Random Forest
- Train/test split (75/25) se model accuracy check karta hai
- Confusion matrix aur ROC curve (with AUC score) se performance visualize karta hai
- Random Forest se feature importance nikal ke dikhata hai ki kaunsa factor churn ko sabse zyada affect karta hai

## 📊 Expected Outcome
Supervised learning aur model evaluation ka hands-on experience.

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python predictive_modeling.py
```
Results `outputs/` folder mein save honge.

## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn

## 📈 Results Summary
Teeno models ~77-80% accuracy de rahe hain. Sabse important features: **Contract type**, **Monthly Charges**, aur **Tenure** — ye customer churn predict karne mein sabse zyada help karte hain.
