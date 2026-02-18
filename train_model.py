import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# Load data
df = pd.read_csv('data.csv')

# Clean Target
def clean_target(x):
    if pd.isna(x): return np.nan
    x = str(x).strip().lower()
    if 'mild' in x: return 'Mild'
    if 'severe' in x and 'moderately' not in x: return 'Severe'
    if 'moderate' in x: return 'Moderately Severe'
    return np.nan

df['Target'] = df['Severity of pancreatitis as per Atlanta'].apply(clean_target)
df = df.dropna(subset=['Target'])

# Prepare Features
df['Sex'] = df['Sex'].fillna('Male').map({'Male': 0, 'Female': 1})
df['Etiology'] = df['Etiology'].fillna('Unknown')
le_et = LabelEncoder()
df['Et_Enc'] = le_et.fit_transform(df['Etiology'])

cols = ['S amylase', 'S. Lipase', 'Calcium', 'Crp', 'Age', 'S albumin']
for c in cols:
    df[c] = pd.to_numeric(df[c], errors='coerce').fillna(df[c].median())

# Train
feats = ['S amylase', 'S. Lipase', 'Calcium', 'Crp', 'Age', 'Sex', 'Et_Enc', 'S albumin']
le_t = LabelEncoder()
y = le_t.fit_transform(df['Target'])
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(df[feats], y)

# Save
with open('pancreatitis_model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'le_t': le_t, 'le_et': le_et, 'feats': feats}, f)
print("Model created!")