import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

def clean_data(df, train_medians=None, is_train=True):
    """
    Mentor-Approved Cleaning:
    - Extracts Clan IDs from strings
    - Maps Booleans to 1/0
    - Maps categorical strings to integers
    - Explicitly captures the 'Vampire' missing data signal
    """
    df = df.copy()

    # 1. Feature Engineering: Ancestral Code extraction (Engineering precision)
    if 'ancestral_code' in df.columns:
        df['clan_id'] = df['ancestral_code'].str.extract(r'(\d+)').astype(float)
        df.drop(columns=['ancestral_code'], inplace=True)

    # 2. Domain-Specific Interaction: Limb Residuals
    if 'limb_ratio_B' in df.columns and 'height_index' in df.columns:
        df['limb_residual'] = df['limb_ratio_B'] - df['height_index']
        df.drop(columns=['limb_ratio_B'], inplace=True)

    # 3. Boolean to Integer (Strict 1-0 mapping)
    if 'symmetry_flag' in df.columns:
        df['symmetry_flag'] = df['symmetry_flag'].map(
            {True: 1, False: 0, 'True': 1, 'False': 0}
        ).fillna(0).astype(int)

    # 4. Dance Style to Integer Mapping
    dance_map = {
        'Hambogris': 0, 'Slängpolskorgris': 1, 'Polkagris': 2,
        'Schottisgris': 3, 'Polskorgris': 4
    }
    df['dance_style'] = df['dance_style'].map(dance_map).fillna(-1).astype(int)

    # 5. Strategic Missing Value Handling (The Vampire Signal)
    # We create a binary flag AND use a sentinel value for the numeric column
    df['diet_signal_1_missing'] = df['diet_signal_1'].isnull().astype(int)
    df['diet_signal_1'] = pd.to_numeric(df['diet_signal_1'], errors='coerce')

    # 6. Median Imputation (Only for columns that aren't the Vampire Signal)
    if is_train:
        # Calculate medians on numeric columns only
        train_medians = df.drop(columns=['species'], errors='ignore').median(numeric_only=True)
    
    # Apply medians to everything else (height, agility, etc.)
    df.fillna(train_medians, inplace=True)
    
    # Ensure all features are numeric now
    label_col = 'species' if 'species' in df.columns else None
    for c in [col for col in df.columns if col != label_col]:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

    if is_train:
        # Drop rows where target is missing, if any
        df.dropna(subset=['species'], inplace=True)
        return df, train_medians
    
    return df

def run_experiment():
    # Load raw data
    try:
        train_raw = pd.read_csv('TrainOnMe_orig.csv')
        eval_raw = pd.read_csv('EvaluateOnMe.csv')
    except FileNotFoundError:
        print("Critical Error: Source files missing.")
        return

    # Clean data using friend's improved logic
    train_clean, medians = clean_data(train_raw, is_train=True)
    eval_clean = clean_data(eval_raw, train_medians=medians, is_train=False)

    # Separate Features and Target
    Xtrain = train_clean.drop(columns=['species'])
    
    # Target Encoding
    target_le = LabelEncoder()
    ytrain = target_le.fit_transform(train_clean['species'])
    
    Xeval = eval_clean # Already has no 'species' column

    # Model Selection Strategy
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=500, max_features='sqrt'),
        "AdaBoost (Depth 5)": AdaBoostClassifier(
            base_estimator=DecisionTreeClassifier(max_depth=5), 
            n_estimators=200, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=42)
    }

    best_model = None
    best_score = 0

    print("--- Model Performance Comparison ---")
    for name, model in models.items():
        scores = cross_val_score(model, Xtrain, ytrain, cv=5)
        mean_score = scores.mean()
        print(f"{name}: {mean_score:.4f} (+/- {scores.std() * 2:.3f})")

        if mean_score > best_score:
            best_score = mean_score
            best_model = model

    # Final training and prediction
    print(f"\nWinner: {best_model.__class__.__name__}")
    best_model.fit(Xtrain, ytrain)
    predictions = best_model.predict(Xeval)
    
    # Decode back to strings (Vampire, Giant, etc.)
    decoded_labels = target_le.inverse_transform(predictions)

    # Save to file
    with open('labels.txt', 'w') as f:
        for label in decoded_labels:
            f.write(f"{label}\n")
    print("Predictions exported to labels.txt.")

if __name__ == "__main__":
    run_experiment()