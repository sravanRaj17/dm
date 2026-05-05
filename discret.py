import pandas as pd
import numpy as np
from sklearn.datasets import load_iris

# Load dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# -------------------------------
# (a) Discretization
# -------------------------------
# Convert petal length into categories
df['petal length (cm)'] = pd.cut(df['petal length (cm)'],
                                bins=3,
                                labels=['Low', 'Medium', 'High'])

# -------------------------------
# (b) Eliminating Outliers (IQR method)
# -------------------------------
Q1 = df['sepal length (cm)'].quantile(0.25)
Q3 = df['sepal length (cm)'].quantile(0.75)
IQR = Q3 - Q1

# Remove outliers
df = df[(df['sepal length (cm)'] >= Q1 - 1.5*IQR) &
        (df['sepal length (cm)'] <= Q3 + 1.5*IQR)]

print(df.head())