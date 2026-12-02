import json

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.strip("\n").splitlines(True)}

cells = [
    md("# Iris Flower Classification\nCodeAlpha ML task: flower ki species predict karna (Setosa, Versicolor, Virginica)."),

    md("## 1. Imports aur data load"),
    code("""import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
sns.set_theme(style="whitegrid")

df = pd.read_csv("Iris.csv")
df.head()"""),

    md("## 2. Data samajhna (EDA)"),
    code("""print(df.shape)
print(df.isna().sum())
df = df.drop(columns=["Id"])   # Id sirf row number hai
df["Species"].value_counts()"""),
    code("df.describe()"),
    code("""sns.pairplot(df, hue="Species", corner=True)
plt.show()"""),
    code("""features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.show()"""),
    md("**Observation:** Setosa alag dikhta hai. Petal length aur width sabse useful features hain. Versicolor aur Virginica thode overlap karte hain."),

    md("## 3. Train/Test split"),
    code("""X, y = df[features], df["Species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
X_train.shape, X_test.shape"""),

    md("## 4. Models train aur compare"),
    code("""models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}
rows = []
for name, m in models.items():
    cv = cross_val_score(m, X_train, y_train, cv=5).mean()
    m.fit(X_train, y_train)
    rows.append({"Model": name, "CV Accuracy": cv,
                 "Test Accuracy": accuracy_score(y_test, m.predict(X_test))})
results = pd.DataFrame(rows).sort_values("Test Accuracy", ascending=False)
results"""),

    md("## 5. Best model ka evaluation"),
    code("""best = models[results.iloc[0]["Model"]]
pred = best.predict(X_test)
print(classification_report(y_test, pred))
sns.heatmap(confusion_matrix(y_test, pred, labels=best.classes_), annot=True, fmt="d",
            cmap="Blues", xticklabels=best.classes_, yticklabels=best.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()"""),

    md("## 6. Naye flower ki prediction"),
    code("""sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=features)
best.predict(sample)[0]"""),

    md("## Conclusion\nSab models ~90-97% accuracy dete hain. Test set sirf 30 samples ka hai, isliye cross-validation score zyada reliable comparison hai."),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("Iris_Classification.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Iris_Classification.ipynb ban gaya!")