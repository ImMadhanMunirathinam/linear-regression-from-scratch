# Word counts in one email
count_free = 2
count_offer = 1

# Word probabilities if the email is spam
p_free_spam = 0.6
p_offer_spam = 0.4

# Word probabilities if the email is not spam
p_free_not_spam = 0.2
p_offer_not_spam = 0.8

spam_likelihood = (p_free_spam ** count_free) * (
    p_offer_spam ** count_offer
)

print("Spam likelihood:", spam_likelihood)

not_spam_likelihood = (p_free_not_spam ** count_free) * (
    p_offer_not_spam ** count_offer
)

print("Not-spam likelihood:", not_spam_likelihood)

p_spam = 0.2
p_not_spam = 0.8

spam_score = spam_likelihood * p_spam
not_spam_score = not_spam_likelihood * p_not_spam

print("Spam score:", spam_score)
print("Not-spam score:", not_spam_score)

total_score = spam_score + not_spam_score

p_spam_given_email = spam_score / total_score
p_not_spam_given_email = not_spam_score / total_score

print("P(spam | email):", p_spam_given_email)
print("P(not spam | email):", p_not_spam_given_email)
print("Sum:", p_spam_given_email + p_not_spam_given_email)

spam_counts = {
    "free": 3,
    "offer": 1,
    "urgent": 0,
}

not_spam_counts = {
    "free": 1,
    "offer": 3,
    "urgent": 1,
}

vocabulary_size = len(spam_counts)
total_words = sum(spam_counts.values())

p_urgent_spam_smoothed = (
    spam_counts["urgent"] + 1
) / (total_words + vocabulary_size)

print("Smoothed P(urgent | spam):", p_urgent_spam_smoothed)

smoothed_probabilities = {}

for word, count in spam_counts.items():
    smoothed_probabilities[word] = (
        (count + 1) / (total_words + vocabulary_size)
    )

print("Smoothed probabilities:", smoothed_probabilities)
print("Probability sum:", sum(smoothed_probabilities.values()))

def laplace_smooth(counts):
    vocabulary_size = len(counts)
    total_words = sum(counts.values())

    probabilities = {}

    for word, count in counts.items():
        probabilities[word] = (
            (count + 1) / (total_words + vocabulary_size)
        )

    return probabilities


print(laplace_smooth(spam_counts))

spam_word_probs = laplace_smooth(spam_counts)
not_spam_word_probs = laplace_smooth(not_spam_counts)

print("Spam word probabilities:", spam_word_probs)
print("Not-spam word probabilities:", not_spam_word_probs)

def multinomial_likelihood(email_counts, word_probs):
    likelihood = 1.0

    for word, count in email_counts.items():
        likelihood *= word_probs[word] ** count

    return likelihood

email_counts = {
    "free": 2,
    "offer": 1,
    "urgent": 0,
}

spam_likelihood = multinomial_likelihood(
    email_counts, spam_word_probs
)
not_spam_likelihood = multinomial_likelihood(
    email_counts, not_spam_word_probs
)

print("Spam likelihood:", spam_likelihood)
print("Not-spam likelihood:", not_spam_likelihood)

def classify_email(email_counts, spam_word_probs, not_spam_word_probs):
    spam_likelihood = multinomial_likelihood(
        email_counts, spam_word_probs
    )
    not_spam_likelihood = multinomial_likelihood(
        email_counts, not_spam_word_probs
    )

    spam_score = spam_likelihood * p_spam
    not_spam_score = not_spam_likelihood * p_not_spam

    total_score = spam_score + not_spam_score

    p_spam_posterior = spam_score / total_score
    p_not_spam_posterior = not_spam_score / total_score

    return p_spam_posterior, p_not_spam_posterior

p_spam_result, p_not_spam_result = classify_email(
    email_counts,
    spam_word_probs,
    not_spam_word_probs,
)

print("Spam probability:", p_spam_result)
print("Not-spam probability:", p_not_spam_result)