import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris 

iris=load_iris()
data=iris.data
feature_names=iris.feature_names

print("using 5 rows :")
df=pd.DataFrame(data,columns=feature_names)
print(df.head())

k=3
kmeans=KMeans(n_clusters=k,random_state=42)

df['clusters']=kmeans.fit_predict(data)

cluster_mean=df.groupby('cluster').mean()
print('mean of this :',cluster_mean)
cluster_std=df.groupby('cluster').std()
print("standard deviation : ",cluster_std)

plt.figure()
