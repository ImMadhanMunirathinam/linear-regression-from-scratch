import numpy as np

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

ones = np.ones((X.shape[0], 1))
X_with_bias = np.hstack((ones, X))

print("Original shape:", X.shape)
print("With-bias shape:", X_with_bias.shape)
print("Target shape:", y.shape)


XtX = X_with_bias.T @ X_with_bias
Xty = X_with_bias.T @ y

print("XᵀX shape:", XtX.shape)
print("Xᵀy shape:", Xty.shape)

parameters = np.linalg.solve(XtX, Xty)

print("Parameters [bias, weight_1, weight_2, weight_3]:")
print(parameters)

predictions = X_with_bias @ parameters
print("predictions:", predictions)
print("actual:", y)


errors = predictions - y
mse = np.mean(errors ** 2)

print("errors:", errors)
print("MSE:", mse)