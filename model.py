import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load Titanic dataset
df = pd.read_csv("titanic.csv")

# Preprocessing
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Convert Gender to numeric
df['Gender'] = df['Sex'].map({'male': 0, 'female': 1})

# One-hot encode Embarked
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)  # Creates Embarked_Q, Embarked_S

# Features and target
features = ['Pclass', 'Gender', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked_Q', 'Embarked_S']
X = df[features]
y = df['Survived']

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=65)
model.fit(X, y)

# 8.Predict Loan Default
# prd = model.predict([[1,0,10,0,2,6000,0,0]])
# print(prd)

# Save the trained model
fh = open("trained_model.pkl", "wb")
pickle.dump(model, fh)
fh.close()

print("Model trained and saved!")
