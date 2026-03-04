from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_iris
from sklearn.ensemble import AdaBoostClassifier

# X, y = load_iris(return_X_y=True)
# clf = AdaBoostClassifier(n_estimators=100)
# scores = cross_val_score(clf, X, y, cv=5)
# print(scores.mean())


# Multi-class AdaBoosted Decision Trees
from sklearn.datasets import make_gaussian_quantiles

X, y = make_gaussian_quantiles(
     n_samples=2_000, n_features=10, n_classes=3, random_state=1
)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
     X, y, train_size=0.7, random_state=42
)

from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

weak_learner = DecisionTreeClassifier(max_leaf_nodes=8)
scores = cross_val_score(weak_learner, X_train, y_train, cv=5)
print("Cross-validation scores for weak learner (decisionTree):", scores)
print("Mean cross-validation score for weak learner: %0.2f" % scores.mean())
print("Std of cross-validation scores for weak learner: %0.2f" % scores.std())

n_estimators = 300

adaboost_clf = AdaBoostClassifier(
    base_estimator=weak_learner,
    n_estimators=n_estimators,
    random_state=42,
).fit(X_train, y_train)

# Cross-validation
scores = cross_val_score(adaboost_clf, X_train, y_train, cv=5)
print("Cross-validation scores (AdaBoost Decision Tree ):", scores)
print("Mean cross-validation score: %0.2f" % scores.mean()) 
print("Std of cross-validation scores for AdaBoosted learner: %0.2f" % scores.std())


# Random Forest as weak learner
from sklearn.ensemble import RandomForestClassifier

weak_learner = RandomForestClassifier(n_estimators=300)
weak_learner = weak_learner.fit(X_train, y_train)
scores = cross_val_score(weak_learner, X_train, y_train, cv=5)
print("Cross-validation scores for weak learner (Random Forest):", scores)
print("Mean cross-validation score for weak learner: %0.2f" % scores.mean())
print("Std of cross-validation scores for weak learner: %0.2f" % scores.std())

n_estimators = 300

adaboost_clf = AdaBoostClassifier(
    base_estimator=weak_learner,
    n_estimators=n_estimators,
    random_state=42,
).fit(X_train, y_train)

scores = cross_val_score(adaboost_clf, X_train, y_train, cv=5)
print("Cross-validation scores for AdaBoosted Random Forest:", scores)
print("Mean cross-validation score for AdaBoosted Random Forest: %0.2f" % scores.mean())
print("Std of cross-validation scores for AdaBoosted Random Forest: %0.2f" % scores.std())
