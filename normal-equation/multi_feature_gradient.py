import numpy as np

X = np.array([
    [1.0, 0.0],
    [0.0, 2.0],
])

y = np.array([2.0, 4.0])

w = np.array([0.0, 0.0])
b = 0.0

predictions = X @ w + b
errors = predictions - y

print("Predictions:", predictions)
print("Errors:", errors)

dw = 2 * (X.T @ errors) / len(y)
db = 2 * np.mean(errors)

print("Weight gradients:", dw)
print("Bias gradient:", db)


alpha = 0.1

w = w - alpha * dw
b = b - alpha * db

print("Updated weights:", w)
print("Updated bias:", b)

new_predictions = X @ w + b
new_errors = new_predictions - y
new_mse = np.mean(new_errors ** 2)

print("New predictions:", new_predictions)
print("New errors:", new_errors)
print("New MSE:", new_mse)

w = np.array([0.0, 0.0])
b = 0.0
alpha = 0.1

loss_history = []

for step in range(100):
    predictions = X @ w + b
    errors = predictions - y

    dw = 2 * (X.T @ errors) / len(y)
    db = 2 * np.mean(errors)

    w = w - alpha * dw
    b = b - alpha * db

    updated_predictions = X @ w + b
    mse = np.mean((updated_predictions - y) ** 2)
    loss_history.append(mse)

print("Final weights:", w)
print("Final bias:", b)
print("Final MSE:", loss_history[-1])

final_predictions = X @ w + b
print("Final predictions:", final_predictions)
print("Actual targets:", y)

final_predictions = X @ w + b
print("Final predictions:", final_predictions)
print("Actual targets:", y)