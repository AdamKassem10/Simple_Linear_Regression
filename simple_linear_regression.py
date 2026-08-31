# Simple Linear Regression
# Predicting salary based on years of experience
#
# y = b0 + b1*x1
# y = dependent variable (salary)
# x1 = independent variable (years of experience)
# b0 = y-intercept (constant)
# b1 = slope, shows how much y changes for every 1 unit increase in x1
#
# The model is trained using the Ordinary Least Squares method, which finds
# the line that minimizes the sum of squared residuals (the vertical distance
# between each actual data point and the predicted point on the line)

# Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Importing the dataset
dataset = pd.read_csv('Salary_Data.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

# Splitting the dataset into training set and test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Training the Simple Linear Regression model on the training set
from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(X_train, y_train)

# Predicting the test set results
y_pred = regressor.predict(X_test)

# Visualizing the training set results
plt.scatter(X_train, y_train, color='red')
plt.plot(X_train, regressor.predict(X_train), color='blue')
plt.title('Salary vs Experience (Training Set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

# Visualizing the test set results
plt.scatter(X_test, y_test, color='red')
plt.plot(X_train, regressor.predict(X_train), color='blue')  # no need to change anything, we get the same regression line
plt.title('Salary vs Experience (Test Set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

# Bonus

# Making a single prediction (for example the salary of an employee with 12 years of experience)
print(regressor.predict([[12]]))
# Note: the predict method expects a 2D array as input
# 12 -> scalar
# [12] -> 1D array
# [[12]] -> 2D array

# Getting the final linear regression equation with the values of the coefficients
print(regressor.coef_)
print(regressor.intercept_)
# Salary = 9345.94 * YearsExperience + 26816.19
