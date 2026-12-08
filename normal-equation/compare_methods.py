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

print("X shape:", X.shape)
print("y shape:", y.shape)

# Calculate the mean and standard deviation of each feature column
mu = X.mean(axis=0)
sigma = X.std(axis=0)

# Standardize each feature
X_scaled = (X - mu) / sigma

print("Feature means:", mu)
print("Feature standard deviations:", sigma)
print("Scaled X shape:", X_scaled.shape)
print("Scaled feature means:", X_scaled.mean(axis=0))

ones = np.ones((X_scaled.shape[0], 1))
X_scaled_with_bias = np.hstack((ones, X_scaled))

print("Scaled features shape:", X_scaled.shape)
print("With-bias shape:", X_scaled_with_bias.shape)

XtX = X_scaled_with_bias.T @ X_scaled_with_bias
Xty = X_scaled_with_bias.T @ y

theta_normal = np.linalg.solve(XtX, Xty)

print("Normal-equation parameters:", theta_normal)

predictions_normal = X_scaled_with_bias @ theta_normal
mse_normal = np.mean((predictions_normal - y) ** 2)

print("Normal-equation predictions:", predictions_normal)
print("Normal-equation training MSE:", mse_normal)

# Start gradient descent from zero parameters
w_gd = np.zeros(X_scaled.shape[1])
b_gd = 0.0

alpha = 0.1

print("Starting weights:", w_gd)
print("Starting bias:", b_gd)

y_hat_initial = X_scaled @ w_gd + b_gd
print("Initial predictions:", y_hat_initial)

errors_initial = y_hat_initial - y
print("Initial errors:", errors_initial)

slope_w = 2 * (X_scaled.T @ errors_initial) / len(y)
slope_b = 2 * np.mean(errors_initial)

print("Weight gradients:", slope_w)
print("Bias gradient:", slope_b)

w_gd = w_gd - alpha * slope_w
b_gd = b_gd - alpha * slope_b

print("Weights after one update:", w_gd)
print("Bias after one update:", b_gd)

y_hat_after_one_update = X_scaled @ w_gd + b_gd
mse_after_one_update = np.mean((y_hat_after_one_update - y) ** 2)

print("Predictions after one update:", y_hat_after_one_update)
print("MSE after one update:", mse_after_one_update)


mse_initial = np.mean((y_hat_initial - y) ** 2)

print("Initial MSE:", mse_initial)
print("MSE after one update:", mse_after_one_update)

w_gd = np.zeros(X_scaled.shape[1])
b_gd = 0.0
alpha = 0.1

loss_history = []

for step in range(1000):
    # 1. Predict with the current parameters
    y_hat = X_scaled @ w_gd + b_gd

    # 2. Calculate errors and gradients
    errors = y_hat - y
    slope_w = 2 * (X_scaled.T @ errors) / len(y)
    slope_b = 2 * np.mean(errors)

    # 3. Update parameters
    w_gd = w_gd - alpha * slope_w
    b_gd = b_gd - alpha * slope_b

    # 4. Measure loss after this update
    y_hat_updated = X_scaled @ w_gd + b_gd
    mse = np.mean((y_hat_updated - y) ** 2)
    loss_history.append(mse)

print("Weights after training:", w_gd)
print("Bias after training:", b_gd)
print("MSE after training:", loss_history[-1])

theta_gd = np.concatenate(([b_gd], w_gd))

print("Normal parameters:", theta_normal)
print("Gradient-descent parameters:", theta_gd)
print("Close match:", np.allclose(theta_normal, theta_gd, atol=1e-6))