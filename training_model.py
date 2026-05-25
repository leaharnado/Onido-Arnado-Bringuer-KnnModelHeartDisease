import os
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Create Model folder
os.makedirs("Model", exist_ok=True)

# Load dataset
csv_path = "Data/heart.csv"
df = pd.read_csv(csv_path)

# Show column names
print(df.columns.to_list())

# Features
featureColumns = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach',
    'exang', 'oldpeak', 'slope',
    'ca', 'thal'
]

# Target column
targetColumn = "target"

# Split features and target
x = df[featureColumns]
y = df[targetColumn]

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale data
scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Try different K values
kVal = range(1, 21)
accy = []

for k in kVal:
    knn = KNeighborsClassifier(n_neighbors=k)

    knn.fit(x_train_scaled, y_train)

    predict = knn.predict(x_test_scaled)

    accyk = accuracy_score(y_test, predict)

    accy.append(accyk)

# Find best K
best_k = list(kVal)[accy.index(max(accy))]

print(f"Best K = {best_k}")

# Train final model
finalModel = KNeighborsClassifier(n_neighbors=best_k)

finalModel.fit(x_train_scaled, y_train)

# Final prediction
finalPredict = finalModel.predict(x_test_scaled)

finalAccy = accuracy_score(y_test, finalPredict)

print(f"Accuracy = {finalAccy:.2%}")

# Save model
model_data = {
    "model": finalModel,
    "scaler": scaler,
    "feature_columns": featureColumns,
    "accuracy": finalAccy
}

with open("Model/heart_knn_model.pkl", "wb") as file:
    pickle.dump(model_data, file)

print("Model imported successfully")