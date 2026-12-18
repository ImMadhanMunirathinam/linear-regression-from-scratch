# Class probabilities before seeing the clues
p_spam = 0.2
p_not_spam = 0.8

# Clue probabilities, assuming the email is spam
p_free_given_spam = 0.7
p_urgent_given_spam = 0.6

# Clue probabilities, assuming the email is not spam
p_free_given_not_spam = 0.1
p_urgent_given_not_spam = 0.05

# Assume the two clues are conditionally independent
p_clues_given_spam = p_free_given_spam * p_urgent_given_spam
p_clues_given_not_spam = (
    p_free_given_not_spam * p_urgent_given_not_spam
)

print("P(both clues | spam):", p_clues_given_spam)
print("P(both clues | not spam):", p_clues_given_not_spam)

spam_score = p_clues_given_spam * p_spam
not_spam_score = p_clues_given_not_spam * p_not_spam

print("Spam score:", spam_score)
print("Not-spam score:", not_spam_score)

total_score = spam_score + not_spam_score

p_spam_given_clues = spam_score / total_score
p_not_spam_given_clues = not_spam_score / total_score

print("P(spam | both clues):", p_spam_given_clues)
print("P(not spam | both clues):", p_not_spam_given_clues)
print("Sum:", p_spam_given_clues + p_not_spam_given_clues)

def spam_probability(has_free, has_urgent):
    if has_free:
        p_free_spam = p_free_given_spam
        p_free_not_spam = p_free_given_not_spam
    else:
        p_free_spam = 1 - p_free_given_spam
        p_free_not_spam = 1 - p_free_given_not_spam

    if has_urgent:
        p_urgent_spam = p_urgent_given_spam
        p_urgent_not_spam = p_urgent_given_not_spam
    else:
        p_urgent_spam = 1 - p_urgent_given_spam
        p_urgent_not_spam = 1 - p_urgent_given_not_spam

    # Naive Bayes: multiply clue probabilities within each class
    p_clues_spam = p_free_spam * p_urgent_spam
    p_clues_not_spam = p_free_not_spam * p_urgent_not_spam

    # Include how common each class is
    spam_score = p_clues_spam * p_spam
    not_spam_score = p_clues_not_spam * p_not_spam

    # Normalize the scores into probabilities
    return spam_score / (spam_score + not_spam_score)

print(spam_probability(has_free=True, has_urgent=True))

print("Both clues:", spam_probability(True, True))
print("Free only:", spam_probability(True, False))
print("Urgent only:", spam_probability(False, True))
print("Neither clue:", spam_probability(False, False))