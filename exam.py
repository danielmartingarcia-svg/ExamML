import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier


def import_training_data(filepath):
    '''
    Objective: Load the training dataset, handle missing values, and encode categorical features.
    Updated: Uses an encoder dictionary to support multiple categorical columns correctly.
    '''
    df = pd.read_csv(filepath)

    # Clean "Bullshit" data: Force numeric columns to be numeric, turning strings into NaNs
    # This prevents the whole column from being treated as 'object' due to noise.
    for col in df.columns:
        if col not in ['species', 'dance_style', 'ancestral_code', 'symmetry_flag']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Handle missing values 
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'bool':
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())

    # Encode categorical features (Dictionary ensures mapping is saved for each column)
    encoders = {}
    categorical_cols = df.select_dtypes(include=['object', 'bool']).columns.drop('species', errors='ignore')
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # Encode target variable separately
    target_encoder = LabelEncoder()
    df['species'] = target_encoder.fit_transform(df['species'])

    y = df['species'].values
    X = df.drop(columns=['species']).values

    return X, y, encoders, target_encoder
    
def import_evaluation_data(filepath, encoders):
    '''
    Objective: Load evaluation data using the same encoders used during training.
    '''
    df = pd.read_csv(filepath)

    # Consistency: Force numeric types just like in training
    for col in df.columns:
        if col not in encoders:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Handle missing values
    for col in df.columns:
        if col in encoders:
            df[col] = df[col].fillna(df[col].mode()[0])
            le = encoders[col]
            # Handle unseen labels by mapping them to the most frequent training label
            df[col] = df[col].map(lambda s: s if s in le.classes_ else le.classes_[0])
            df[col] = le.transform(df[col].astype(str))
        else:
            df[col] = df[col].fillna(df[col].median())

    return df.values

def decode_predictions(preds, target_encoder):
    '''
    Objective: Decode predicted numbers back to string labels.
    '''
    return target_encoder.inverse_transform(preds)

if __name__ == "__main__":
    train_data = 'TrainOnMe_orig.csv'
    test_data = 'EvaluateOnMe.csv'

    try:
        # Load and encode
        Xtrain, ytrain, encoders, target_encoder = import_training_data(train_data)
        Xtest = import_evaluation_data(test_data, encoders)
    except FileNotFoundError:
        print("Error: CSV files not found.")
        exit()

    # Initialize models
    # Increased n_estimators and depth for better generalization on dirty data
    ada_dt = AdaBoostClassifier(
        base_estimator=DecisionTreeClassifier(max_depth=5), 
        n_estimators=200, 
        random_state=42
    )
    rf = RandomForestClassifier(n_estimators=500, ax_features='sqrt')

    # More models
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42)
   

    models = {
        "AdaBoosted DT": ada_dt,
        "Random Forest": rf,
        "Gradient Boosting": gb
    }

    better_classifier = None
    best_score = 0
    for name, model in models.items():
        scores = cross_val_score(model, Xtrain, ytrain, cv=5)
        print(f"{name} Mean CV Score: {scores.mean():.3f}")
        # and STD for insight into stability
        print(f"\t\t\tStd: {scores.std():.3f}")

        if scores.mean() > best_score:
            best_score = scores.mean()
            better_classifier = name

    # Train the best model on the full training set
    best_model = models[better_classifier].fit(Xtrain, ytrain)
    preds = best_model.predict(Xtest)
    
    # Decode to strings (e.g., 0 -> "Giant")
    decoded_preds = decode_predictions(preds, target_encoder)

    # FINAL EXAM FORMATTING: .txt file, no header, no index, one label per line
    with open('labels.txt', 'w') as f:
        for label in decoded_preds:
            f.write(f"{label}\n")
    
    print(f"Predictions saved to labels.txt using {better_classifier}.")