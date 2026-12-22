import numpy as np

email_training_samples = np.array(["A", "B" ,"C"])

print (email_training_samples)
print (email_training_samples.shape)

rng = np.random.default_rng(42)

bootstrap_sample = rng.choice(email_training_samples, size=3, replace=True)
print("Bootstrap sample:", bootstrap_sample)

sample_indices = rng.choice(3, size=3, replace=True)
print(sample_indices)

selected_samples = email_training_samples[sample_indices]
print(selected_samples)

feature = np.array([1, 0, 1])
label = np.array(["spam", "not spam", "not spam"])

selected_feature = feature[sample_indices]
selected_label = label [sample_indices]

print (selected_feature)
print (selected_label)