import pandas as pd 
from sklearn.datasets import load_iris 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.model_selection import train_test_split 
iris = load_iris() 
X = iris.data 
y = iris.target 
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42) 
model = KNeighborsClassifier(n_neighbors=3) 
model.fit(x_train, y_train) 
y_pred = model.predict(x_test) 
print("Predicted Classes:") 
print(y_pred) 
from sklearn.metrics import accuracy_score 
accuracy = accuracy_score(y_test, y_pred) 
print("Accuracy:", accuracy) 