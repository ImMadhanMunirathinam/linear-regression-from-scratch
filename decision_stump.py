import numpy as np

# Feature: does the email contain "free"?
contains_free = np.array([1, 1, 1, 1, 0, 0, 0, 0])

# Label: 1 means spam; 0 means not spam
y = np.array([1, 1, 1, 0, 1, 0, 0, 0])

print("Feature shape:", contains_free.shape)
print("Label shape:", y.shape)

free_spam = np.sum((contains_free == 1) & (y == 1))
free_not_spam = np.sum((contains_free == 1) & (y == 0))

no_free_spam = np.sum((contains_free == 0) & (y == 1))
no_free_not_spam = np.sum((contains_free == 0) & (y == 0))

print("Contains free: spam =", free_spam, ", not spam =", free_not_spam)
print("No free: spam =", no_free_spam, ", not spam =", no_free_not_spam)

def gini_impurity(spam_count, not_spam_count):
    total = spam_count + not_spam_count
    p_spam = spam_count / total
    p_not_spam = not_spam_count / total
    return 1 - (p_spam ** 2 + p_not_spam ** 2)

gini_free = gini_impurity(free_spam, free_not_spam)
gini_no_free = gini_impurity(no_free_spam, no_free_not_spam)

print("Gini, contains free:", gini_free)
print("Gini, no free:", gini_no_free)

weighted_child_gini = (
    (4 / 8) * gini_free
    + (4 / 8) * gini_no_free
)

print("Weighted child Gini:", weighted_child_gini)

parent_spam = np.sum(y == 1)
parent_not_spam = np.sum(y == 0)

parent_gini = gini_impurity(parent_spam, parent_not_spam)
impurity_reduction = parent_gini - weighted_child_gini

print("Parent Gini:", parent_gini)
print("Impurity reduction:", impurity_reduction)

prediction_free = 1 if free_spam > free_not_spam else 0
prediction_no_free = 1 if no_free_spam > no_free_not_spam else 0

print("Prediction when contains free (1=spam):", prediction_free)
print("Prediction when no free (1=spam):", prediction_no_free)

y_pred = np.where(contains_free == 1, prediction_free, prediction_no_free)

print("Actual labels:   ", y)
print("Predicted labels:", y_pred)

correct = np.sum(y_pred == y)
accuracy = correct / len(y)

print("Correct predictions:", correct)
print("Training accuracy:", accuracy)

tp = np.sum((y == 1) & (y_pred == 1))
fn = np.sum((y == 1) & (y_pred == 0))
fp = np.sum((y == 0) & (y_pred == 1))
tn = np.sum((y == 0) & (y_pred == 0))

print("TP:", tp)
print("FN:", fn)
print("FP:", fp)
print("TN:", tn)

precision = tp / (tp + fp)
recall = tp / (tp + fn)

print("Precision:", precision)
print("Recall:", recall)

def weighted_gini_for_binary_split(feature, y):
    yes = feature == 1
    no = feature == 0

    gini_yes = gini_impurity(
        np.sum(y[yes] == 1),
        np.sum(y[yes] == 0),
    )
    gini_no = gini_impurity(
        np.sum(y[no] == 1),
        np.sum(y[no] == 0),
    )

    return (
        np.sum(yes) / len(y) * gini_yes
        + np.sum(no) / len(y) * gini_no
    )


print("Weighted Gini:", weighted_gini_for_binary_split(contains_free, y))

def impurity_reduction_for_binary_split(feature, y):
    parent_gini = gini_impurity(
        np.sum(y == 1),
        np.sum(y == 0),
    )

    child_gini = weighted_gini_for_binary_split(feature, y)

    return parent_gini - child_gini


print(
    "Impurity reduction:",
    impurity_reduction_for_binary_split(contains_free, y)
)