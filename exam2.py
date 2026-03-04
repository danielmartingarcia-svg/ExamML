import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

def clean_data(df, train_medians=None, is_train=True):
    """
    Refined Feature Engineering & Dictionary Mapping.
    1. Extracts Clan IDs.
    2. Maps Booleans to 1/0.
    3. Maps Strings to specific Integers via hardcoded dictionaries.
    4. Preserves the 'Vampire' missing data signal.
    """
    df = df.copy()

    # 1. Feature Engineering: Ancestral Code extraction
    if 'ancestral_code' in df.columns:
        # Extract the numeric part of 'CLAN_XXXX'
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

    # 4. EXPLICIT DICTIONARY MAPPING (Replacing LabelEncoder)
    dance_map = {
        'Hambogris': 0, 
        'Slängpolskorgris': 1, 
        'Polkagris': 2,
        'Schottisgris': 3, 
        'Polskorgris': 4
    }
    if 'dance_style' in df.columns:
        df['dance_style'] = df['dance_style'].map(dance_map).fillna(-1).astype(int)

    # 5. Strategic Missing Value Handling (The Vampire Signal)
    # Binary flag for missingness + Sentinel value in the column
    df['diet_signal_1_missing'] = df['diet_signal_1'].isnull().astype(int)
    df['diet_signal_1'] = pd.to_numeric(df['diet_signal_1'], errors='coerce')
    # Use -999 as a sentinel value so the tree can split on it
    df['diet_signal_1'] = df['diet_signal_1'].fillna(-999)

    # 6. Target Mapping (Training only)
    species_map = {'Student': 0, 'Giant': 1, 'Vampire': 2, 'Monster': 3}
    inverse_species_map = {v: k for k, v in species_map.items()}
    
    if is_train and 'species' in df.columns:
        df['species'] = df['species'].map(species_map)
        # Drop rows where target is corrupted or missing
        df.dropna(subset=['species'], inplace=True)

    # 7. Median Imputation for noise/remaining missing values
    if is_train:
        train_medians = df.drop(columns=['species'], errors='ignore').median(numeric_only=True)
    
    df.fillna(train_medians, inplace=True)
    
    # Final check: Force all to numeric (handles "Bullshit" strings in numeric columns)
    label_col = 'species' if 'species' in df.columns else None
    for c in [col for col in df.columns if col != label_col]:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

    if is_train:
        return df, train_medians, inverse_species_map
    
    return df

def run_experiment():
    # Load raw data
    try:
        train_raw = pd.read_csv('TrainOnMe_orig.csv')
        eval_raw = pd.read_csv('EvaluateOnMe.csv')
    except FileNotFoundError:
        print("Error: Ensure TrainOnMe_orig.csv and EvaluateOnMe.csv are in the directory.")
        return

    # Process data
    train_clean, medians, target_decoder = clean_data(train_raw, is_train=True)
    eval_clean = clean_data(eval_raw, train_medians=medians, is_train=False)

    # Setup Training Tensors
    Xtrain = train_clean.drop(columns=['species']).values
    ytrain = train_clean['species'].values
    Xeval = eval_clean.values

    # Models
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42),
        "AdaBoost (D5)": AdaBoostClassifier(
            base_estimator=DecisionTreeClassifier(max_depth=5), 
            n_estimators=200, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=250, learning_rate=0.1, random_state=42)
    }

    best_model_name = None
    best_score = 0

    print("--- Cross-Validation Results ---")
    for name, model in models.items():
        scores = cross_val_score(model, Xtrain, ytrain, cv=5)
        print(f"{name}: Mean Accuracy = {scores.mean():.4f}")

        if scores.mean() > best_score:
            best_score = scores.mean()
            best_model_name = name

    # Final Prediction
    winner = models[best_model_name]
    winner.fit(Xtrain, ytrain)
    preds = winner.predict(Xeval)
    
    # Map back to strings using the inverse dictionary
    final_labels = [target_decoder[p] for p in preds]

    # Save output
    with open('labels.txt', 'w') as f:
        for label in final_labels:
            f.write(f"{label}\n")
    
    print(f"\nFinal model: {best_model_name}. Predictions saved to labels.txt.")

if __name__ == "__main__":
    run_experiment()