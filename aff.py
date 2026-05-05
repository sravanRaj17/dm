import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# -----------------------------
# Step 1: Create Dataset
# -----------------------------
data = {
    'Milk':    ['Yes','Yes','No','Yes','Yes'],
    'Bread':   ['Yes','Yes','Yes','Yes','No'],
    'Butter':  ['No','Yes','Yes','Yes','Yes'],
    'Beer':    ['No','Yes','Yes','No','Yes']
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

# -----------------------------
# Step 2: Convert to Binary (0/1)
# -----------------------------
df_binary = df.replace({'Yes':1, 'No':0})

# -----------------------------
# Step 3: Save as ARFF File
# -----------------------------
with open("market.arff", "w") as f:
    f.write("@relation market_basket\n\n")
    
    for col in df.columns:
        f.write(f"@attribute {col} {{Yes,No}}\n")
    
    f.write("\n@data\n")
    
    for row in df.values:
        f.write(",".join(row) + "\n")

print("\nARFF file 'market.arff' created successfully!")

# -----------------------------
# Step 4: Apply Apriori
# -----------------------------
frequent_itemsets = apriori(df_binary, min_support=0.4, use_colnames=True)

print("\nFrequent Itemsets:")
print(frequent_itemsets)

# -----------------------------
# Step 5: Generate Rules
# -----------------------------
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)

print("\nAll Rules:")
print(rules[['antecedents','consequents','support','confidence','lift']])

# -----------------------------
# Step 6: Best Rules
# -----------------------------
best_rules = rules[(rules['confidence'] >= 0.7) & (rules['lift'] > 1)]

print("\nBest Rules:")
print(best_rules[['antecedents','consequents','support','confidence','lift']])