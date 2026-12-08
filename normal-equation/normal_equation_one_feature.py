import numpy as np

x = np.array([0.0, 1.0, 2.0])
y = np.array([2.0, 6.0, 8.0])

X_feature = x.reshape(-1, 1)
ones = np.ones((X_feature.shape[0], 1))
X_with_bias = np.hstack((ones, X_feature))

print("Feature shape:", X_feature.shape)  # (3, 1)
print("With-bias shape:", X_with_bias.shape)  # (3, 2)
print(X_with_bias)

XtX = X_with_bias.T @ X_with_bias
Xty = X_with_bias.T @ y

print("X transpose shape:", X_with_bias.T.shape)
print("XᵀX shape:", XtX.shape)
print("Xᵀy shape:", Xty.shape)
print("XᵀX:\n", XtX)
print("Xᵀy:", Xty)

parameters = np.linalg.solve(XtX, Xty)

b = parameters[0]
w = parameters[1]

print("parameters [b, w]:", parameters)
print("bias:", b)
print("weight:", w)

predictions = X_with_bias @ parameters
print("predictions:", predictions)
print("actual:", y)

errors = predictions - y
print("errors:", errors)

squared_errors = errors ** 2
print("squared errors:", squared_errors)

mse = np.mean(squared_errors)
print ("mse:", mse)