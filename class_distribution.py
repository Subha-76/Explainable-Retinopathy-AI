
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("train.csv")

# Count images in each DR class
class_counts = df["diagnosis"].value_counts().sort_index()

print("DR Class Distribution:")
print(class_counts)

# Plot the distribution
plt.figure(figsize=(9, 5))

ax = sns.barplot(
    x=class_counts.index,
    y=class_counts.values
)

# Add count labels
for container in ax.containers:
    ax.bar_label(container)

plt.title("APTOS Diabetic Retinopathy Class Distribution")
plt.xlabel("DR Severity Grade")
plt.ylabel("Number of Images")
plt.xticks([0, 1, 2, 3, 4],
           ["No DR", "Mild", "Moderate", "Severe", "Proliferative"])

plt.tight_layout()
plt.savefig("class_distribution.png", dpi=300)
plt.show()
