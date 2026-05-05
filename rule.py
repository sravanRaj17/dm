import pandas as pd 
from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score 
iris = load_iris() 
df = pd.DataFrame(iris.data, columns=iris.feature_names) 
df['Actual'] = iris.target 
# Split dataset 
train, test = train_test_split(df, test_size=0.3) 
def classify(row): 
    if row['petal length (cm)'] <= 2.5: 
        return 0 
    elif row['petal width (cm)'] <= 1.8: 
        return 1 
    else: 
        return 2 
test['Predicted'] = test.apply(classify, axis=1) 
print("Accuracy:", accuracy_score(test['Actual'], test['Predicted']))