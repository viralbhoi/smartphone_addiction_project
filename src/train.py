import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib
import os

os.makedirs('models', exist_ok=True)

# Load the data
df = pd.read_csv('../data/data.csv')

# Drop unwanted columns 
X = df.drop(columns=['transaction_id', 'user_id', 'addiction_level', 'addicted_label'])
y = df['addicted_label']

# Define categorical and numerical features
numeric_features = ['age', 'daily_screen_time_hours', 'social_media_hours', 'gaming_hours', 
                    'work_study_hours', 'sleep_hours', 'notifications_per_day', 
                    'app_opens_per_day', 'weekend_screen_time']

categorical_features = ['gender', 'stress_level', 'academic_work_impact']

# Create Preprocessing Pipelines

# Fill missing with median, then scale
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Fill missing, then One-Hot Encode
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine Preprocessors
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Create Final Model Pipeline (Preprocessor + Classifier)
clf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Split data and train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training the pipeline with feature engineering...")
clf_pipeline.fit(X_train, y_train)

# acuracy
accuracy = clf_pipeline.score(X_test, y_test)
print(f"Model Accuracy on Test Set: {accuracy * 100:.2f}%")

# Save the entire pipeline
joblib.dump(clf_pipeline, 'models/addiction_model.pkl')
print("Pipeline saved successfully to 'models/addiction_model.pkl'!")