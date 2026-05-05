import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Load dataset
iris = load_iris()
data = iris.data

# Standardize data (important for DBSCAN)
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Apply DBSCAN
dbscan = DBSCAN(eps=0.8, min_samples=5)
labels = dbscan.fit_predict(scaled_data)

# Convert to DataFrame
df = pd.DataFrame(data, columns=iris.feature_names)
df['Cluster'] = labels

print("Clustered Data (first 10 rows):")
print(df.head(10))

# -----------------------------
# Visualization (2D)
# -----------------------------
plt.figure()

x = scaled_data[:, 0]
y = scaled_data[:, 1]

plt.scatter(x, y, c=labels)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("DBSCAN Clustering (Iris Dataset)")

plt.show()