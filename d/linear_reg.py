import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score 
import matplotlib.pyplot as plt 

df = pd.read_csv("Book1.csv")

print(df.head())

df.fillna(df.mean(), inplace = True)     

X = df[["Hours"]]
y = df["Marks"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

print("Training Data: ", X_train.shape, y_train.shape)
print("Test Data: ", X_test.shape, y_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Actual Marks:", y_test.values)
print("Predicted Marks:", y_pred)

print("MSE: ", mean_squared_error(y_test, y_pred))
print("R-Squared: ",r2_score(y_test, y_pred))

# Scatter plot of actual data points
plt.scatter(X_test, y_test, color="blue", label="Actual")

# Plot the regression line (predicted values)
plt.plot(X_test, y_pred, color='red', label='Regression Line')

#Add labels and title
plt.xlabel("Hours")
plt.ylabel("Marks")
plt.title("Linear Regression: Hours vs Marks")
plt.legend()
plt.show()
