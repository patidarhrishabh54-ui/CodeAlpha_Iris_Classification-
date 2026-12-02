import os
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

OUT_DIR = "outputs"
RANDOM_STATE = 42
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 1. Data load karo ----------
df = pd.read_csv("Iris.csv")
print("Shape:", df.shape)
print(df.head(), "\n")
print("Missing values:", df.isna().sum().sum())
print(df["Species"].value_counts(), "\n")

# Id sirf row number hai, isliye hata do
df = df.drop(columns=["Id"])
features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

# ---------- 2. EDA (data samajhna) ----------
sns.pairplot(df, hue="Species", corner=True)
plt.savefig(f"{OUT_DIR}/pairplot.png", dpi=120, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 5))
sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature correlation")
plt.savefig(f"{OUT_DIR}/correlation.png", dpi=120, bbox_inches="tight")
plt.close()

# ---------- 3. Train / Test split ----------
X, y = df[features], df["Species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# ---------- 4. Models ----------
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
}

results = []
for name, model in models.items():
    cv = cross_val_score(model, X_train, y_train, cv=5).mean()
    model.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, model.predict(X_test))
    results.append({"Model": name, "CV Accuracy": cv, "Test Accuracy": test_acc})

results_df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False)
print(results_df.to_string(index=False), "\n")

plt.figure(figsize=(8, 4))
sns.barplot(data=results_df, x="Test Accuracy", y="Model", color="steelblue")
plt.xlim(0.8, 1.02)
plt.title("Model comparison (test accuracy)")
plt.savefig(f"{OUT_DIR}/model_comparison.png", dpi=120, bbox_inches="tight")
plt.close()

# ---------- 5. Best model ka evaluation ----------
best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]
pred = best_model.predict(X_test)
print("Best model:", best_name)
print(classification_report(y_test, pred))

cm = confusion_matrix(y_test, pred, labels=best_model.classes_)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=best_model.classes_, yticklabels=best_model.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion matrix - {best_name}")
plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()

# ---------- 6. Naye flower ki prediction ----------
sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=features)
print("Sample prediction ->", best_model.predict(sample)[0])