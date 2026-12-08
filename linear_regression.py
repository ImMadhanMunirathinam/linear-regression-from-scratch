import numpy as np
import matplotlib.pyplot as plt

X = np.array([
    [1.2, 2, 30],
    [1.8, 3, 12],
    [2.5, 4, 5],
    [1.0, 2, 45],
    [2.2, 3, 20],
    [3.0, 4, 8],
    [1.5, 3, 25],
    [2.8, 5, 15],
])

y = np.array([3.0, 4.76, 6.45, 2.4, 5.2, 7.14, 4.05, 7.2])

w = np.array([0.0, 0.0, 0.0])
b = 0.0
alpha = 0.1

def scale(X):
    mu = X.mean(axis = 0)
    sigma = X.std(axis = 0)
    X_scaled = (X-mu)/sigma
    return X_scaled, mu, sigma

def predict(X, w, b):
    Y_hat = (X @ w) + b
    return Y_hat

def mse(y_hat, y):
    errors = y_hat - y
    squaredErros = errors ** 2
    return np.mean(squaredErros)

def gradients(X, y, y_hat):
    errors = y_hat - y
    slope_b = 2 * np.mean(errors)
    slope_w = 2 * (X.T @ errors) / len(y)
    return slope_w, slope_b

X_scaled, mu, sigma = scale(X)
Y_hat = predict(X_scaled, w, b)

Loss_history = []

for step in range(100):
    Y_hat = predict(X_scaled, w, b)
    slope_w, slope_b = gradients(X_scaled, y, Y_hat)
    new_w = w - alpha * slope_w
    new_b = b - alpha * slope_b
    
    new_y_hat = predict(X_scaled, new_w, new_b)
    new_loss = mse(new_y_hat, y)
    Loss_history.append(new_loss)
    
    w = new_w
    b = new_b

update_numbers = range(1, len(Loss_history) + 1)
plt.plot(update_numbers, Loss_history)
plt.xlabel("Updates completed")
plt.ylabel("Training MSE")

new_house = np.array([[2.0, 3, 10]])
new_house_scaled = (new_house - mu) / sigma
predicted_price = predict(new_house_scaled, w, b)


print("final Training MSE:", new_loss)
print("Predicted price:", predicted_price[0])
plt.show()
