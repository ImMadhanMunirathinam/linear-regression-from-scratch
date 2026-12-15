import numpy as np
import matplotlib.pyplot as plt

x = np.array([1.0, 2.0])
y = np.array([2.0, 5.0])

w = 1.0
b = 0.0
epsilon = 0.01

def calculate_mse(w, b, x, y):
    predictions = w * x + b
    return np.mean((predictions - y) ** 2)

predictions = w * x + b
errors = predictions - y
dw = 2 * np.mean(errors * x)
db = 2 * np.mean(errors)

original_mse = calculate_mse(w, b, x, y)
nudged_mse = calculate_mse(w + epsilon, b, x, y)

numerical_dw = (nudged_mse - original_mse) / epsilon
analytical_dw = dw

print("Original MSE:", original_mse)
print("MSE after nudging w:", nudged_mse)
print("Numerical weight gradient:", numerical_dw)
print("Analytical weight gradient:", analytical_dw)

nudged_bias_mse = calculate_mse(w, b + epsilon, x, y)
numerical_db = (nudged_bias_mse - original_mse) / epsilon
analytical_db = db

print("MSE after nudging b:", nudged_bias_mse)
print("Numerical bias gradient:", numerical_db)
print("Analytical bias gradient:", analytical_db)

print("Predictions:", predictions)
print("Errors:", errors)



print("Weight gradient:", dw)
print("Bias gradient:", db)

alpha = 0.1

w = w - alpha * dw
b = b - alpha * db

print("Updated weight:", w)
print("Updated bias:", b)

new_predictions = w * x + b
new_errors = new_predictions - y
new_mse = np.mean(new_errors ** 2)

print("New predictions:", new_predictions)
print("New errors:", new_errors)
print("New MSE:", new_mse)

w = 1.0
b = 0.0
alpha = 0.1

initial_predictions = w * x + b
initial_mse = np.mean((initial_predictions - y) ** 2)

print("Starting MSE:", initial_mse)

loss_history = []

for step in range(1000):
    # Predict with the current parameters
    predictions = w * x + b

    # Calculate errors and gradients
    errors = predictions - y
    dw = 2 * np.mean(errors * x)
    db = 2 * np.mean(errors)

    # Update the parameters
    w = w - alpha * dw
    b = b - alpha * db

    # Measure MSE after this update
    updated_predictions = w * x + b
    mse = np.mean((updated_predictions - y) ** 2)
    loss_history.append(mse)

print("Final weight:", w)
print("Final bias:", b)
print("Final MSE:", loss_history[-1])


plt.plot(range(1, len(loss_history) + 1), loss_history)
plt.xlabel("Updates completed")
plt.ylabel("MSE")
plt.title("Gradient Descent Training Loss")
plt.show()