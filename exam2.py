import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

def clean_data(df):
    """
    EXAM STRATEGY: The README says 'there may be problems'.
    Check for: 
    1. Impossible numerical values (e.g., height_index = 99999).
    2. Typos in categorical labels (e.g., 'Student' vs 'student').
    """
    # Example: Drop rows where target is missing
    if 'species' in df.columns:
        df = df.dropna(subset=['species'])
    
    # YOU MUST: Identify and filter outliers here based on your data analysis.
    # df = df[df['height_index'] < some_threshold]
    
    return df

def process_data(df, encoders=None, training=True):
    df = clean_data(df)
    
    # Separate target
    y = None
    if 'species' in df.columns:
        y = df['species']
        df = df.drop(columns=['species'])

    # Handle Missing Values
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())

    # Categorical Encoding (The right way)
    if encoders is None:
        encoders = {}

    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if training:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            # Handle unseen labels in evaluation data safely
            le = encoders[col]
            df[col] = df[col].map(lambda s: s if s in le.classes_ else le.classes_[0])
            df[col] = le.transform(df[col].astype(str))

    return df, y, encoders


def train_and_evaluate(X, y):
    # Scale features! Decision Trees don't strictly need it, 
    # but it's best practice for many ensemble methods.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Use a more sophisticated Random Forest
    model = RandomForestClassifier(
        n_estimators=500, 
        max_depth=15, 
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )

    scores = cross_val_score(model, X_scaled, y, cv=5)
    print(f"Mean CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    model.fit(X_scaled, y)
    return model, scaler

if __name__ == "__main__":
    # Load and Process
    train_df = pd.read_csv('TrainOnMe_orig.csv')
    X_train_processed, y_train, encoders = process_data(train_df, training=True)
    
    # Train
    model, scaler = train_and_evaluate(X_train_processed, y_train)
    
    # Predict on Evaluation Set
    eval_df = pd.read_csv('EvaluateOnMe.csv')
    X_eval_processed, _, _ = process_data(eval_df, encoders=encoders, training=False)
    X_eval_scaled = scaler.transform(X_eval_processed)
    
    predictions = model.predict(X_eval_scaled)
    
    # FINAL SUBMISSION FORMATTING (Strictly follow README)
    with open('labels.txt', 'w') as f:
        for label in predictions:
            f.write(f"{label}\n")
    
    print("Predictions saved to labels.txt. Verify there is no header!")