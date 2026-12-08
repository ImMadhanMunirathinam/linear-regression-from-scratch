# Linear Regression with the Normal Equation

A small learning exercise implementing one-feature linear regression with a bias term using NumPy.

## Model

The model predicts a target value using:

\[
hat{y} = b + wx
\]

where:

- `x` is the input feature
- `w` is the learned weight
- `b` is the learned bias (intercept)
- `ŷ` is the predicted value

## What the script does

1. Reshapes the feature values into a column.
2. Adds a column of ones so the model can learn a bias.
3. Uses the normal equation, solved with `np.linalg.solve`, to find `b` and `w`.
4. Calculates predictions, errors, squared errors, and mean squared error (MSE).

The normal equation is:

\[
(X^T X)\theta = X^T y
\]

where `θ` contains the bias and weight: `[b, w]`.

## Dataset

```text
x = [0, 1, 2]
y = [2, 6, 8]