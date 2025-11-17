import pandas as pd
import os

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'anomaly_label.csv')

# Read the CSV file
df = pd.read_csv(csv_path)

# Count occurrences of each label
label_counts = df['Label'].value_counts()

print("Label Counts:")
print(label_counts)
print("\n")

# Display as a summary
print("Summary:")
for label, count in label_counts.items():
    print(f"{label}: {count}")
