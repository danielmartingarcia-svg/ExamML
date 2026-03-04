from sklearn import tree
from sklearn.model_selection import cross_val_score
import graphviz

# Generate a simple dataset
X = [[0, 0], [1, 1]]
Y = [0, 1]

# Instantiate the Decision Tree Classifier
clf = tree.DecisionTreeClassifier()

# Fit the model to the data
clf = clf.fit(X, Y)

# Visualize the decision tree
dot_data = tree.export_graphviz(clf, out_file=None, 
                                feature_names=['Feature 1', 'Feature 2'],  
                                class_names=['Class 0', 'Class 1'],  
                                filled=True, rounded=True,  
                                special_characters=True)
graph = graphviz.Source(dot_data)
graph.render("decision_tree")  # This will save the visualization as 'decision_tree.pdf'
graph.view()  # This will open the visualization in the default PDF viewer

# Predict the class for a new sample
print(clf.predict([[2., 2.]]))  # Output should be [1] since it's closer to [1, 1] than [0, 0]

# To get the probability estimates for the classes
print(clf.predict_proba([[2., 2.]]))

# Tree regression example
X = [[0, 0], [2, 2]]
y = [0.5, 2.5]
clf = tree.DecisionTreeRegressor()
clf = clf.fit(X, y)
print(clf.predict([[1, 1]]))






