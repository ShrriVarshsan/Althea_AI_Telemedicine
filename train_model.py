import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load CSV
df = pd.read_csv("archive/disease_symptoms_all_combinations.csv")

# Features and target
symptoms = ['Fever','Cough','Fatigue','Headache','RunnyNose','SoreThroat',
            'ChestPain','ShortnessOfBreath','MusclePain','LossOfSmell','Nausea']
X = df[symptoms]
y = df['Disease']

# Train Decision Tree
clf = DecisionTreeClassifier()
clf.fit(X, y)

# Save model
with open("model/disease_model.pkl", "wb") as f:
    pickle.dump(clf, f)

print("Model trained and saved as disease_model.pkl")
