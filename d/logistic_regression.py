import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

df = pd.read_csv("creditcard.csv")

print(df.head())

x = df.drop(["Time", "Class"], axis = 1)
y = df["Class"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

model = LogisticRegression(max_iter = 1000)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
y_prob = model.predict_proba(x_test)[:, 1]

print("Accuracy: ", accuracy_score(y_test, y_pred))
print("Confusion Matrix: ", confusion_matrix(y_test, y_pred))
print("Classification: ", classification_report(y_test, y_pred))

def sigmoid(x):
    return 1/(1 + np.exp(-x))

x_range = np.linspace(0, 1, 100)
plt.figure(figsize = (10, 6))
plt.scatter(y_test, y_prob, alpha = 0.5)
plt.plot(x_range, sigmoid(10 *(x_range - 0.5)))
plt.xlabel("Actual Class")
plt.ylabel("Probability of Fraud")
plt.title("Loggistic Regression: Sigmoidal Curve")
plt.grid()
plt.show()
