'''
Exam: Build and train a classifier given a labeled dataset and then use it to infer the labels of a given unlabeled evaluation dataset. 
Models to analyze: Decision Trees, Adaboosted DT, Random Forests, AdaBoosted RF
Cross-validation: 5-fold cross-validation to evaluate the performance of the models.
'''
# Public available libraries instead of custom implementations: Sklearn, Pandas, Numpy, Graphviz
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder                 # For encoding categorical features
from sklearn.model_selection import cross_val_score            # Cross-validation
from sklearn.ensemble import AdaBoostClassifier                # AdaBoost
from sklearn.tree import DecisionTreeClassifier                # Decision Tree
from sklearn.ensemble import RandomForestClassifier            # Random Forest
import graphviz                                                # For visualizing decision trees

def import_training_data(filepath):
    '''
    Objective: Load the training dataset from a CSV file, handle missing values and  categorical features.
    Output: X (features), y (labels), encoder (for decoding predictions)
    '''
    # Load dataset 
    df = pd.read_csv(filepath)

    # Identify and handle missing values (AdaBoost cannot handle NaNs)
    # For numerical columns, fill with median; for categorical, fill with mode
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'bool':
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())  

    # Encode categorical features
    # Note: 'dance_style' and 'ancestral_code' are strings in your CSV
    
    le = LabelEncoder()
    categorical_cols = ['symmetry_flag', 'dance_style', 'ancestral_code']

    for col in categorical_cols:
        df[col] = le.fit_transform(df[col].astype(str))
    # Separate features and target
    X = df.drop(columns=['species'])
    y = le.fit_transform(df['species']) # Encode target labels (Student, Giant, etc.)
    return X.values, y, le


if __name__ == "__main__":
    # Path to your uploaded training file 
    train_data = 'TrainOnMe_orig.csv'
    test_data = 'TestOnMe_orig.csv'

    try:
        Xtrain, ytrain, encoder = import_training_data(train_data)
        # print("Training data loaded and preprocessed successfully.")
        # print("Feature matrix shape:", Xtrain.shape)
        # print("Label vector shape:", ytrain.shape) 
    except FileNotFoundError:
        print("Error: TrainOnMe_orig.csv not found.")


    # Initialize models
    dt = DecisionTreeClassifier()
    ada_dt = AdaBoostClassifier(base_estimator=DecisionTreeClassifier(), n_estimators=300, random_state=42)

    rf = RandomForestClassifier(n_estimators=300)
    ada_rf = AdaBoostClassifier(base_estimator=RandomForestClassifier(n_estimators=300), n_estimators=300, random_state=42)

    # Cross-validation scores for each model
    models = {
        "Decision Tree": dt,
        "AdaBoosted DT": ada_dt,
        "Random Forest": rf,
        "AdaBoosted RF": ada_rf
    }

    for name, model in models.items():
        scores = cross_val_score(model, Xtrain, ytrain, cv=5)
        print(f"{name} CV Scores: {scores}")
        print(f"{name} Mean CV Score: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")
