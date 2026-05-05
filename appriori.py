import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# Dataset
data = {
    'Milk':    [1, 1, 0, 1, 1],
    'Bread':   [1, 1, 1, 1, 0],
    'Butter':  [0, 1, 1, 1, 1],
    'Jam':    [0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

print("Transaction Dataset:")
print(df)

# Step 1: Frequent Itemsets
frequent_itemsets = apriori(df, min_support=0.4, use_colnames=True)

print("\nFrequent Itemsets:")
print(frequent_itemsets)

# Step 2: Generate Rules
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)

print("\nAll Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

# -----------------------------
# Step 3: Best Rules Filtering
# -----------------------------
best_rules = rules[
    (rules['confidence'] >= 0.7) &
    (rules['lift'] > 1)
]

print("\nBest Rules:")
print(best_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])