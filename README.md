# Iris Flower Classification (CodeAlpha)

Sepal aur petal ki measurements se iris flower ki species predict karta hai:
Iris-setosa, Iris-versicolor, Iris-virginica.

## Dataset
`Iris.csv`: 150 samples, 4 features, 3 balanced classes (50 each), koi missing value nahi.

## Files
- `Iris.csv`: dataset
- `iris_classification.py`: poora pipeline
- `Iris_Classification.ipynb`: step by step notebook
- `requirements.txt`: libraries
- `outputs/`: generated plots

## Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python iris_classification.py
```

## Approach
1. Data load kiya aur `Id` column hataya
2. EDA: pair plot aur correlation heatmap
3. Stratified 80/20 train-test split
4. 5 models train kiye: Logistic Regression, KNN, SVM, Decision Tree, Random Forest
5. Cross-validation aur test accuracy se compare kiya
6. Best model ko classification report aur confusion matrix se evaluate kiya

## Results
Sab models ~90-97% accuracy dete hain. SVM is split par best raha (96.7%).
Setosa perfectly classify hota hai; galtiyan sirf Versicolor/Virginica me hoti hain.

## Tech
Python, pandas, scikit-learn, matplotlib, seaborn