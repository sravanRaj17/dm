import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

# Load dataset
iris = load_iris()
data = iris.data

# -----------------------------
# Step 1: Dendrogram
# -----------------------------
plt.figure()

linked = linkage(data, method='ward')

dendrogram(linked)
plt.title("Dendrogram - Hierarchical Clustering")
plt.xlabel("Data Points")
plt.ylabel("Distance")

plt.show()

# -----------------------------
# Step 2: Form Clusters
# -----------------------------
model = AgglomerativeClustering(n_clusters=3)
labels = model.fit_predict(data)

# Create DataFrame
df = pd.DataFrame(data, columns=iris.feature_names)
df['Cluster'] = labels

print("Clustered Data (first 10 rows):")
print(df.head(10))
#now print about hierachical clustering
print("")