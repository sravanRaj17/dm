import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import pairwise_distances

iris=load_iris()
data=iris.data
feature_names=iris.feature_names

print("the first 5 rows :")
df=pd.DataFrame(data,columns=feature_names)
print(df.head())

sample_data=data[:5]

eculidean_matrix=pairwise_distances(sample_data,metric='euclidean')
print("eculidean matrix :\n")
print(eculidean_matrix)

manhattan_matrix=pairwise_distances(sample_data,metric='manhattan')
print("manhattan : \n")
print(manhattan_matrix)

minkowshiki