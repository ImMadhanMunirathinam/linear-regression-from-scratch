import numpy as np
import matplotlib.pyplot as plt

x = np.array([1.0, 2.0])
y = np.array([2.0, 5.0])

w = 1.0
b = 0.0

predictions = w * x + b
errors = predictions - y

print("Predictions:", predictions)
print("Errors:", errors)

dw = 2 * np.mean(errors * x)
db = 2 * np.mean(errors)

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