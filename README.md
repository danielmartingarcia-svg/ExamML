# ExamML-DD2421-TEN

## Build and train a classifier
You must build and train a classifier given a labeled dataset and then use it to infer the labels of a given unlabeled evaluation dataset. 

You must then submit the inferred labels in a specified format, which will be compared to our evaluation data that has the correct labels (not shared, held out). 

If you want an unbiased estimate of how your model is performing, you can do your own train/test split using the supplied training data. After the competition/exam we will also publish the held-out true labels enabling you to compute your exact score.

## Logistics:
The training and evaluation dataset files are formatted as comma-separated values: Each line being an observation. 
Like real data, there may be problems with some of the entries in the training dataset file.


## Submission:
You must submit two things: 
1) your code (a zipfile is fine, but NO OTHER compression, e.g., rar); 
2) a text file (with ".txt" as an extension) where each line is ONLY the label inferred by your system in the same order as that of the evaluation dataset file. 
3) If you do not submit these TWO files in these ways you will receive ZERO points. 
4) If you send for example a rar compressed file you will also receive a ZERO.
5) If you submit only one zip file containing your code and predicted labels, you will receive ZERO.
6) Be sure the labels your system generates are exactly the same as those appearing in the training dataset.
7) Your label file should not contain any extra data such as a header or index column. 
8) If your label file has a header or index column, you will receive ZERO.

## Bulshit:
Make sure the classifier you use in the end is the best you think you can create.
No questions will be answered from the instructors. Ask the data!
Use this opportunity to prepare for the exam!

## Provided files:
Training data  (variables x and example labels y): TrainOnMe_orig.csv
Evaluation data (only variables x, you have to infer labels y): EvaluateOnMe.csv