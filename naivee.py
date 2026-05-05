import pandas as pd 
from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 
from sklearn.naive_bayes import GaussianNB 
from sklearn.metrics import accuracy_score 
# Load dataset 
iris = load_iris() 
X = iris.data 
y = iris.target 
# Split dataset into training and testing 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3) 
# Create Naive Bayes model 
model = GaussianNB() 
# Train the model 
model.fit(X_train, y_train) 
# Predict test data 
y_pred = model.predict(X_test) 
# Print predictions 
print("Predicted values:", y_pred) 
# Calculate accuracy 
print("Accuracy:", accuracy_score(y_test, y_pred)) 