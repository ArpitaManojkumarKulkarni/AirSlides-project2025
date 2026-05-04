# ml_models/train_knn.py

import numpy as np
import os
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load preprocessed data
print("[INFO] Loading data...")
DATA_PATH = os.path.dirname(__file__)
X_train = np.load(os.path.join(DATA_PATH, "X_train.npy"))
X_test = np.load(os.path.join(DATA_PATH, "X_test.npy"))
y_train = np.load(os.path.join(DATA_PATH, "y_train.npy"))
y_test = np.load(os.path.join(DATA_PATH, "y_test.npy"))
class_names = np.load(os.path.join(DATA_PATH, "class_names.npy"))

# Flatten for KNN
X_train_flat = X_train.reshape(len(X_train), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

# Define hyperparameter grid
param_grid = {
    'n_neighbors': [3, 5, 7, 9]
}

print("[INFO] Starting GridSearchCV...")
start_train = time.time()
grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=3, scoring='accuracy', verbose=2, n_jobs=1)
grid.fit(X_train_flat, y_train)
end_train = time.time()

print(f"[INFO] Best parameters: {grid.best_params_}")
print(f"[INFO] Training time: {end_train - start_train:.2f} seconds")

# Save model
best_model = grid.best_estimator_
joblib.dump(best_model, os.path.join(DATA_PATH, "knn_model.pkl"))
print("[INFO] KNN model saved to knn_model.pkl")

# Plot validation curve
results = grid.cv_results_
k_values = param_grid['n_neighbors']
mean_scores = results['mean_test_score']

plt.figure()
plt.plot(k_values, mean_scores, marker='o')
plt.title("KNN Validation Accuracy vs. k")
plt.xlabel("Number of Neighbors (k)")
plt.ylabel("Mean CV Accuracy")
plt.grid(True)
plt.savefig(os.path.join(DATA_PATH, "knn_validation_curve.png"))
plt.show()

# Evaluate
start_test = time.time()
y_pred = best_model.predict(X_test_flat)
end_test = time.time()

acc = accuracy_score(y_test, y_pred)
print(f"\n[INFO] Test Accuracy: {acc:.4f}")
print(f"[INFO] Prediction time: {(end_test - start_test)*1000:.2f} ms")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=class_names, yticklabels=class_names)
plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(os.path.join(DATA_PATH, "knn_confusion_matrix.png"))
plt.show()
