import numpy as np

def calculate_distances(X_train, query):
    return np.abs(X_train - query)

# One feature per example: a numeric spam score
X_train = np.array([1.0, 2.0, 8.0, 9.0])
y_train = np.array(["not spam", "not spam", "spam", "spam"])

query = 8.5

print("Training scores:", X_train)
print("Training labels:", y_train)
print("Query score:", query)

distances = calculate_distances(X_train, query)

print("Distances:", distances)

k = 3

nearest_indices = np.argsort(distances)[:k]

print("Nearest indices:", nearest_indices)
print("Nearest scores:", X_train[nearest_indices])
print("Nearest labels:", y_train[nearest_indices])

nearest_labels = y_train[nearest_indices]

spam_votes = np.sum(nearest_labels == "spam")
not_spam_votes = np.sum(nearest_labels == "not spam")

if spam_votes > not_spam_votes:
    prediction = "spam"
else:
    prediction = "not spam"

print("Spam votes:", spam_votes)
print("Not-spam votes:", not_spam_votes)
print("Predicted class:", prediction)

def get_nearest_indices(distances, k):
    return np.argsort(distances)[:k]

distances = calculate_distances(X_train, query)
nearest_indices = get_nearest_indices(distances, k=3)

print("Nearest indices:", nearest_indices)
print("Nearest labels:", y_train[nearest_indices])

def majority_vote(nearest_labels):
    spam_votes = np.sum(nearest_labels == "spam")
    not_spam_votes = np.sum(nearest_labels == "not spam")

    if spam_votes > not_spam_votes:
        return "spam"
    return "not spam"

nearest_labels = y_train[nearest_indices]
prediction = majority_vote(nearest_labels)

print("Prediction:", prediction)

def predict_knn(X_train, y_train, query, k):
    distances = calculate_distances(X_train, query)
    nearest_indices = get_nearest_indices(distances, k)
    nearest_labels = y_train[nearest_indices]
    return majority_vote(nearest_labels)

prediction = predict_knn(X_train, y_train, query=8.5, k=3)
print("KNN prediction:", prediction)

prediction = predict_knn(X_train, y_train, query=1.5, k=3)
print("KNN prediction for 1.5:", prediction)