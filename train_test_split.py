import numpy as np
from sklearn.model_selection import train_test_split

X = np.array([
    [1.2, 2, 30],
    [1.8, 3, 12],
    [2.5, 4, 5],
    [1.0, 2, 45],
    [2.2, 3, 20],
    [3.0, 4, 8],
    [1.5, 3, 25],
    [2.8, 5, 15],
], dtype=float)

y = np.array([3.0, 4.76, 6.45, 2.4, 5.2, 7.14, 4.05, 7.2])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print("Training feature shape:", X_train.shape)
print("Test feature shape:", X_test.shape)
print("Training target shape:", y_train.shape)
print("Test target shape:", y_test.shape)

print("\nTraining examples:")
for features, target in zip(X_train, y_train):
    print("features:", features, "| target:", target)

print("\nTest examples:")
for features, target in zip(X_test, y_test):
    print("features:", features, "| target:", target)

mu_train = X_train.mean(axis=0)
sigma_train = X_train.std(axis=0)

print("Training feature means:", mu_train)
print("Training feature standard deviations:", sigma_train)

X_train_scaled = (X_train - mu_train) / sigma_train
X_test_scaled = (X_test - mu_train) / sigma_train

print("Scaled training shape:", X_train_scaled.shape)
print("Scaled test shape:", X_test_scaled.shape)
print("Scaled training means:", X_train_scaled.mean(axis=0))

train_ones = np.ones((X_train_scaled.shape[0], 1))
test_ones = np.ones((X_test_scaled.shape[0], 1))

X_train_with_bias = np.hstack((train_ones, X_train_scaled))
X_test_with_bias = np.hstack((test_ones, X_test_scaled))

print("Training design matrix shape:", X_train_with_bias.shape)
print("Test design matrix shape:", X_test_with_bias.shape)

XtX_train = X_train_with_bias.T @ X_train_with_bias
Xty_train = X_train_with_bias.T @ y_train

theta_train = np.linalg.solve(XtX_train, Xty_train)

print("Parameters [bias, weight_1, weight_2, weight_3]:")
print(theta_train)

y_test_pred = X_test_with_bias @ theta_train

print("Test predictions:", y_test_pred)
print("Actual test targets:", y_test)

test_errors = y_test_pred - y_test
test_mse = np.mean(test_errors ** 2)

print("Test errors:", test_errors)
print("Test MSE:", test_mse)