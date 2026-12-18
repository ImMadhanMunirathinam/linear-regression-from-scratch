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