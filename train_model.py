import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Generate Synthetic Data matching UniversalBank structure
np.random.seed(42)
n_samples = 1000

income = np.random.randint(20, 200, n_samples)
cc_avg = np.random.uniform(0.5, 10.0, n_samples)
age = np.random.randint(23, 65, n_samples)
experience = age - 22
education = np.random.randint(1, 4, n_samples)

# Simple approval condition logic
loan_approved = np.where((income > 100) & (cc_avg > 3.0), 1, 0)

df = pd.DataFrame({
    'Age': age,
    'Experience': experience,
    'Income': income,
    'CCAvg': cc_avg,
    'Education': education,
    'Personal Loan': loan_approved
})

X = df.drop(columns=['Personal Loan'])
y = df['Personal Loan']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Random Forest Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)

# Save binary assets (.pkl)
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save sample dataset CSV
df.to_csv('UniversalBank.csv', index=False)

print("Successfully generated: rf_model.pkl, scaler.pkl, and UniversalBank.csv!")
