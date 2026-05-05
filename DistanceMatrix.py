import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import pairwise_distances

# Load Iris dataset
iris = load_iris()
data = iris.data
feature_names = iris.feature_names

# Convert to DataFrame for better display
df = pd.DataFrame(data, columns=feature_names)

print("First 5 rows of Iris dataset:")
print(df.head())

# To keep output manageable, use first 10 samples
sample_data = data[:5]

print("\nUsing first 5 samples for distance matrix:\n")
print(pd.DataFrame(sample_data, columns=feature_names))

# 1. Euclidean Distance Matrix
euclidean_matrix = pairwise_distances(sample_data, metric='euclidean')
print("\nEuclidean Distance Matrix:")
print(pd.DataFrame(euclidean_matrix))

# 2. Manhattan Distance Matrix
manhattan_matrix = pairwise_distances(sample_data, metric='manhattan')
print("\nManhattan Distance Matrix:")
print(pd.DataFrame(manhattan_matrix))

# 3. Minkowski Distance Matrix (p=3)
minkowski_matrix = pairwise_distances(sample_data, metric='minkowski', p=3)
print("\nMinkowski Distance Matrix (p=3):")
print(pd.DataFrame(minkowski_matrix))

# 4. Cosine Distance Matrix
cosine_matrix = pairwise_distances(sample_data, metric='cosine')
print("\nCosine Distance Matrix:")
print(pd.DataFrame(cosine_matrix))