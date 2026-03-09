import pandas as pd
import numpy as np

from sklearn.model_selection import cross_val_score
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

def import_data(filepath, train_medians=None, is_train=True):
    '''
    Objective: Load data, engineer features, and ensure 100% numeric output.
    Uses explicit dictionary mapping for strings and booleans.
    '''
    df = pd.read_csv(filepath)
    
    label_names_mapping = {
        'Student': 1,
        'Giant': 2,
        'Vampire': 3
    }

    # 1. Target Encoding (Training Only)
    if is_train:
        if 'species' in df.columns:
            # Drop rows where target is NaN/corrupted before mapping
            df = df.dropna(subset=['species'])
            df['species'] = df['species'].map(label_names_mapping).astype(int)
            
    # 2. Extract Clan ID (Feature Engineering)
    if 'ancestral_code' in df.columns:
        df['ancestral_code'] = df['ancestral_code'].str.extract(r'(\d+)').astype(float)

    # # Remove ascentral
    # if 'ancestral_code' in df.columns:
    #     df = df.drop(columns=['ancestral_code'])

    if 'limb_ratio_B' in df.columns and 'height_index' in df.columns:
        # The Proportional Signal
        df['limb_height_ratio'] = df['limb_ratio_B'] / (df['height_index'] + 1e-9) 
        
        # The Differential Signal
        df['limb_height_diff'] = df['limb_ratio_B'] - df['height_index']
        
        # Keep the original features. 
        

    # 3. Clean Numeric Noise & Booleans
    if 'symmetry_flag' in df.columns:
        df['symmetry_flag'] = df['symmetry_flag'].map(
            {True: 1, False: 0, 'True': 1, 'False': 0}
        ).fillna(0).astype(int)

    # Convert all potential numeric columns, forcing "Bullshit" strings to NaN
    cols_to_fix = df.columns.drop(['species', 'dance_style'], errors='ignore')
    for col in cols_to_fix:
        # Explicitly ignore the Vampire signal for general corruption flagging
        if col != 'diet_signal_1':
            # Create a boolean mask: True if it was a non-null string that becomes NaN
            was_corrupted = pd.to_numeric(df[col], errors='coerce').isnull() & df[col].notnull()
            # Only create a flag feature if corruption actually exists in this column
            if was_corrupted.any():
                df[f'{col}_corrupted_flag'] = was_corrupted.astype(int)
        
        # Now safely coerce
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 4. Explicit Dance Mapping
    dance_map = {'Hambogris': 1, 'Slängpolskorgris': 2, 'Polkagris': 3, 'Schottisgris': 4, 'Polskorgris': 5}
    if 'dance_style' in df.columns:
        df['dance_style'] = df['dance_style'].map(dance_map).fillna(-1).astype(int)

    # 5. The Vampire Signal (Missing Data Engineering)
    df['diet_signal_1_missing'] = df['diet_signal_1'].isnull().astype(int)
    # Use -999 as a sentinel for the tree to separate the Vampire class
    df['diet_signal_1'] = df['diet_signal_1'].fillna(-999)

    # 6. Robust Imputation (Handle remaining NaNs from "Bullshit" data)
    # We must use training medians for evaluation to avoid leakage.
    if is_train:
        train_medians = df.drop(columns=['species'], errors='ignore').median()
    
    df = df.fillna(train_medians)

    return df, label_names_mapping, train_medians
    
if __name__ == "__main__":
    train_file = 'TrainOnMe_orig.csv'
    test_file = 'EvaluateOnMe.csv'

    try:
        # Load and process training data
        train_df, label_map, medians = import_data(train_file, is_train=True)
        Xtrain = train_df.drop(columns=['species']).values 
        ytrain = train_df['species'].values
        
        # Load and process evaluation data using training medians
        test_df, _, _ = import_data(test_file, train_medians=medians, is_train=False)
        Xtest = test_df.values
        
    except FileNotFoundError:
        print("Error: CSV files not found.")
        exit()

    # Model definition
    models = {
        "AdaBoosted DT": AdaBoostClassifier(
            base_estimator=DecisionTreeClassifier(max_depth=5), 
            n_estimators=500, random_state=42
        ),
        "Random Forest": RandomForestClassifier(n_estimators=500, random_state=42),
        "Gradient Boost": GradientBoostingClassifier(n_estimators=250, learning_rate=0.1, random_state=42)
    }

    best_name = None
    best_score = 0
    print("--- Cross-Validation Results ---")
    for name, model in models.items():
        scores = cross_val_score(model, Xtrain, ytrain, cv=5)
        print(f"{name}: {scores.mean():.4f} \t\t (Std: {scores.std():.3f})")
        if scores.mean() > best_score:
            best_score = scores.mean()
            best_name = name

    # Fit best model and predict
    final_model = models[best_name].fit(Xtrain, ytrain)
    preds = final_model.predict(Xtest)
    
    # Decode
    inverse_map = {v: k for k, v in label_map.items()}
    decoded_preds = [inverse_map[p] for p in preds]

    # Save output
    with open('predictions.txt', 'w') as f:
        for label in decoded_preds:
            f.write(f"{label}\n")
    
    print(f"\nFinal: {best_name} selected. Predictions saved to predictions.txt.")