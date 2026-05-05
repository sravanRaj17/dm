import numpy as np
import pandas as pd
from sklearn.datasets import load_iris


iris=load_iris()
data=iris.data

df=pd.DataFrame(data,feature_names=iris.feature_names)


Q1=df['Petal length (cm)'].quantile(0.25)
Q3=df['Petal length (cm)'].quantile(0.25)

IQR=Q3-Q1


df=