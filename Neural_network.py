# Neural Network - Diabetes Project
# Nasreen-ml

import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# 1. Data edukkam
data = load_diabetes()
X = data.data
y = (data.target > 140).astype(int)  # 1 = High Sugar, 0 = Normal

# 2. Train / Test aayi pirikkam
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Numbers ne same size aakkam
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. ITHAANU BRAIN - Neural Network
model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42)

# 5. Padippikkam - Training
model.fit(X_train, y_train)

# 6. Exam ezhuthikkam - Testing
y_pred = model.predict(X_test)

# 7. Mark nokkam
accuracy = accuracy_score(y_test, y_pred)
print("Neural Network Accuracy:", accuracy)
