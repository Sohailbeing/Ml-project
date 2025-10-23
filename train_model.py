import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("house_data.csv")

# Handle missing values
for col in ['area','bedrooms','bathrooms','price']:
    data[col] = data[col].fillna(data[col].mean())
data['locality'] = data['locality'].fillna('Unknown')

# One-hot encode locality
X = pd.get_dummies(data[['area','bedrooms','bathrooms','locality']])
y = data['price']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model and feature columns
pickle.dump(model, open("model.pkl","wb"))
pickle.dump(X.columns.tolist(), open("feature_columns.pkl","wb"))

print("Training complete!")
