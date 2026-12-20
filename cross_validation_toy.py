import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([0, 0, 0, 1, 1, 1])


kf = KFold(n_splits=3, shuffle=True, random_state=42)

for fold_number, (train_indices, validation_indices) in enumerate(
    kf.split(X), start=1
):
    print(f"\nFold {fold_number}")
    print("Training indices:", train_indices)
    print("Validation indices:", validation_indices)
    print("Validation labels:", y[validation_indices])

knn = KNeighborsClassifier(n_neighbors=1)

scores = cross_val_score(
    knn,
    X,
    y,
    cv=kf,
    scoring="accuracy"
)

print("Accuracy for each fold:", scores)
print("Mean cross-validation accuracy:", scores.mean())

print("X shape:", X.shape)
print("y shape:", y.shape)