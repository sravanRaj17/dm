import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans

# Load Iris dataset
iris = load_iris()
data = iris.data
feature_names = iris.feature_names

df = pd.DataFrame(data, columns=feature_names)

# Apply K-Means (k = 3)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
df['Cluster'] = kmeans.fit_predict(data)

# -----------------------------
# Cluster Mean Values
# -----------------------------
cluster_means = df.groupby('Cluster').mean()
print("Cluster Mean Values:\n", cluster_means)

# -----------------------------
# Cluster Standard Deviation
# -----------------------------
cluster_std = df.groupby('Cluster').std()
print("\nCluster Standard Deviation:\n", cluster_std)

# -----------------------------
# Visualization (2D)
# -----------------------------
plt.figure()

# Use first two features for plotting
x = data[:, 0]  # sepal length
y = data[:, 1]  # sepal width

plt.scatter(x, y, c=df['Cluster'])

# Plot centroids
centroids = kmeans.cluster_centers_
plt.scatter(centroids[:, 0], centroids[:, 1], marker='X')

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("K-Means Clustering (Iris Dataset)")

plt.show()