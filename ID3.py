import pandas as pd 
from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 
from sklearn.tree import DecisionTreeClassifier, export_text 
from sklearn.metrics import accuracy_score 
 
iris=load_iris() 

X=iris.data 
y=iris.target 


x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42) 

model = DecisionTreeClassifier() 


model.fit(x_train, y_train) 


y_pred = model.predict(x_test) 



accuracy=accuracy_score(y_test, y_pred) 


print(export_text(model, feature_names=iris.feature_names)) 
print("Accuracy:", accuracy) 