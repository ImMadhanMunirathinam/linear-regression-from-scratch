# Linear Regression from Scratch

My first machine learning project, built while learning the fundamentals of supervised learning. 

Instead of using scikit-learn, this script implements multivariate linear regression entirely from scratch using NumPy to predict housing prices based on three input features.

## What It Does
* **Feature Scaling:** Applies Z-score standardization (`mean = 0`, `std = 1`) so gradient descent converges smoothly.
* **Batch Gradient Descent:** Iteratively updates weights ($w$) and bias ($b$) over 100 steps using partial derivatives of the cost function.
* **Loss Tracking:** Computes Mean Squared Error (MSE) at each step and plots the training loss curve using Matplotlib.
* **Inference:** Scales a new unseen data point using the training set's $\mu$ and $\sigma$ to make a price prediction.

## Tech Stack
* Python 3
* NumPy
* Matplotlib

## How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com
   ```
2. Install the required libraries:
   ```bash
   pip install numpy matplotlib
   ```
3. Run the script:
   ```bash
   python linear_regression.py
   ```
