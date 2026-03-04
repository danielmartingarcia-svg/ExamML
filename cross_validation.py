import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn import svm
from sklearn.model_selection import cross_val_score

from sklearn.model_selection import KFold

X, y = datasets.load_iris(return_X_y=True)

# Suport Vector Machine Classifier with linear kernel
clf = svm.SVC(kernel='linear', C=1, random_state=42)

# Perform 5-fold cross-validation to get accuracy scores
scores = cross_val_score(clf, X, y, cv=5) # cv=5 means 5-fold cross-validation
print(scores)
print("%0.2f accuracy with a standard deviation of %0.2f" % (scores.mean(), scores.std()))
