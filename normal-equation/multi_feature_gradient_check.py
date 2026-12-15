import numpy as np

X = np.array([
    [1.0, 0.0],
    [0.0, 2.0],
])

y = np.array([2.0, 4.0])

w = np.array([0.0, 0.0])
b = 0.0
epsilon = 0.01

def calculate_mse(X, y, w, b):
    predictions = X @ w + b
    return np.mean((predictions - y) ** 2)

# Analytical gradient for both weights
predictions = X @ w + b
errors = predictions - y
dw = 2 * (X.T @ errors) / len(y)

# Numerical gradient for only the first weight
w_nudged = w.copy()
w_nudged[0] += epsilon

original_mse = calculate_mse(X, y, w, b)
nudged_mse = calculate_mse(X, y, w_nudged, b)
numerical_dw0 = (nudged_mse - original_mse) / epsilon

print("Analytical gradient for first weight:", dw[0])
print("Numerical gradient for first weight:", numerical_dw0)

w_nudged_second = w.copy()
w_nudged_second[1] += epsilon

nudged_second_mse = calculate_mse(X, y, w_nudged_second, b)
numerical_dw1 = (nudged_second_mse - original_mse) / epsilon

print("Analytical gradient for second weight:", dw[1])
print("Numerical gradient for second weight:", numerical_dw1)

db = 2 * np.mean(errors)

b_nudged = b + epsilon
nudged_bias_mse = calculate_mse(X, y, w, b_nudged)
numerical_db = (nudged_bias_mse - original_mse) / epsilon

print("Analytical bias gradient:", db)
print("Numerical bias gradient:", numerical_db)