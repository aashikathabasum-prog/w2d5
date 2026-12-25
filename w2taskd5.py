# Week 2 Project: End-to-End Preprocessing Pipeline
# Step 1: Import required libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
# Step 2: Create a sample dataset
data = {
    'Age': [22, 25, 30, 35, 40, 28, 32, 45,
            26, 38, 29, 50, 33, 41, 24, 36],
    'Salary': [20000, 25000, 30000, 35000, 40000,
               28000, np.nan, 50000, 22000, 42000,
               31000, 55000, 33000, 45000, 21000, 39000],
    'City': ['Bangalore', 'Chennai', 'Mumbai', 'Delhi',
             'Bangalore', 'Mumbai', 'Delhi', np.nan,
             'Chennai', 'Bangalore', 'Mumbai', 'Delhi',
             'Chennai', 'Bangalore', 'Mumbai', 'Delhi'],
    'Education': ['UG', 'PG', 'UG', 'PG', 'PG', 'UG',
                  'PG', 'UG', 'UG', 'PG', 'UG', 'PG',
                  'UG', 'PG', 'UG', 'PG'],
    'Purchased': [0, 0, 1, 1, 1, 0, 1, 1,
                  0, 1, 0, 1, 0, 1, 0, 1]
}
df = pd.DataFrame(data)
# Display original dataset
print("Original Dataset:")
print(df)
# Step 3: Separate input features and target
X = df.drop('Purchased', axis=1)
y = df['Purchased']
# Identify numerical and categorical columns
numerical_features = ['Age', 'Salary']
categorical_features = ['City', 'Education']
# Step 4: Create numerical preprocessing pipeline
numerical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
# Step 5: Create categorical preprocessing pipeline
categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])
# Step 6: Combine both preprocessing pipelines
preprocessor = ColumnTransformer(transformers=[
    ('num', numerical_pipeline, numerical_features),
    ('cat', categorical_pipeline, categorical_features)
])
# Step 7: Create complete machine learning pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])
# Step 8: Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)
print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
# Step 9: Train the complete pipeline
model_pipeline.fit(X_train, y_train)
# Step 10: Make predictions
y_pred = model_pipeline.predict(X_test)
# Step 11: Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
# Step 12: Perform cross-validation
cv_scores = cross_val_score(
    model_pipeline, X, y,
    cv=4,
    scoring='accuracy'
)
print("\nCross Validation Scores:", cv_scores)
print("Average CV Accuracy:", np.mean(cv_scores))
# Step 13: Test the preprocessing pipeline
assert X_train.shape[0] + X_test.shape[0] == len(df)
assert not np.isnan(cv_scores).any()
assert len(y_pred) == len(y_test)
print("\nAll tests passed successfully!")
