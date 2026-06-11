# Iris Flower Classification
# Algorithms: KNN and Decision Tree

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

# ── 1. Load Dataset ──────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nClass Distribution:")
print(df['species'].value_counts())

# ── 2. Exploratory Data Analysis (EDA) ───────────────────────────
sns.pairplot(df, hue='species', palette='Set2')
plt.suptitle('Iris Dataset - Pairplot', y=1.02)
plt.savefig('pairplot.png', bbox_inches='tight')
plt.show()

# ── 3. Prepare Data ───────────────────────────────────────────────
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {len(X_train)}, Test samples: {len(X_test)}")

# ── 4. KNN Model ──────────────────────────────────────────────────
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

print("\n===== K-Nearest Neighbors =====")
print(f"Accuracy: {accuracy_score(y_test, knn_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, knn_pred, target_names=iris.target_names))

# KNN Confusion Matrix
fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_predictions(
    y_test, knn_pred, display_labels=iris.target_names, ax=ax, colorbar=False
)
ax.set_title("KNN - Confusion Matrix")
plt.savefig('knn_confusion_matrix.png')
plt.show()

# ── 5. Decision Tree Model ────────────────────────────────────────
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

print("\n===== Decision Tree =====")
print(f"Accuracy: {accuracy_score(y_test, dt_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, dt_pred, target_names=iris.target_names))

# Decision Tree Confusion Matrix
fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_predictions(
    y_test, dt_pred, display_labels=iris.target_names, ax=ax, colorbar=False
)
ax.set_title("Decision Tree - Confusion Matrix")
plt.savefig('dt_confusion_matrix.png')
plt.show()

# Decision Tree Visualization
plt.figure(figsize=(12, 6))
plot_tree(dt, feature_names=iris.feature_names,
          class_names=iris.target_names, filled=True)
plt.title("Decision Tree Structure")
plt.savefig('decision_tree.png', bbox_inches='tight')
plt.show()

print("\nDone! All plots saved as PNG files.")
