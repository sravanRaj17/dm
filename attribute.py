import pandas as pd
import numpy as np
from sklearn.datasets import load_iris

# Load dataset
iris = load_iris()
df = pd.DataFrame(iris.data, feature_names=iris.feature_names)

# Add target column
df['species'] = iris.target

# Create missing values (for example)
df.iloc[0,0] = np.nan

# Handling missing values (fill with mean)
df.fillna(df.mean(numeric_only=True), inplace=True)

# Attribute selection (choose only some columns)
df = df[['sepal length (cm)', 'petal length (cm)', 'species']]

print(df.head())