def gini_impurity(spam_count, not_spam_count):
    total = spam_count + not_spam_count

    p_spam = spam_count / total
    p_not_spam = not_spam_count / total

    return 1 - (p_spam ** 2 + p_not_spam ** 2)


print(gini_impurity(4, 1))

gini_free = gini_impurity(4, 1)
gini_no_free = gini_impurity(1, 4)

total = 10
weighted_child_gini = (
    (5 / total) * gini_free
    + (5 / total) * gini_no_free
)

print("Weighted child Gini:", weighted_child_gini)

parent_gini = gini_impurity(5, 5)
impurity_reduction = parent_gini - weighted_child_gini

print("Parent Gini:", parent_gini)
print("Impurity reduction:", impurity_reduction)

gini_urgent = gini_impurity(2, 3)
gini_no_urgent = gini_impurity(3, 2)

weighted_urgent_gini = (
    (5 / 10) * gini_urgent
    + (5 / 10) * gini_no_urgent
)

urgent_reduction = parent_gini - weighted_urgent_gini

free_reduction = impurity_reduction

print("Urgent split weighted Gini:", weighted_urgent_gini)
print("Urgent split impurity reduction:", urgent_reduction)

if free_reduction > urgent_reduction:
    print("Better split: contains free?")
else:
    print("Better split: contains urgent?")