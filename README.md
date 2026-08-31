# Simple_Linear_Regression
# Simple Linear Regression

Predicting salary based on years of experience using a simple linear regression model.

## Overview

This project builds a linear regression model that finds the relationship between years of experience and salary. The model learns a line of best fit and uses it to predict salaries for new data points.

The equation the model is based on:

y = b0 + b1 * x1


- `y` - dependent variable (salary)
- `x1` - independent variable (years of experience)
- `b0` - y-intercept (constant)
- `b1` - slope, how much salary changes for every extra year of experience

## How the model is trained

The line of best fit is found using the Ordinary Least Squares method. This works by projecting each data point vertically onto the regression line, measuring the difference between the actual value and the predicted value (called the residual), and choosing the b0 and b1 values that minimize the sum of squared residuals.

residual = y_actual - y_predicted


## Dataset

`Salary_Data.csv` contains 30 rows with two columns:
- `YearsExperience`
- `Salary`

## What the script does

1. Imports the dataset and splits it into a training set and a test set (80/20 split)
2. Trains a Linear Regression model from scikit-learn on the training set
3. Predicts salaries on the test set
4. Plots the training set results and the test set results against the regression line
5. Makes a single prediction for an employee with 12 years of experience
6. Prints the final regression equation using the model's coefficients

## Results

The model predicts a salary of about **$138,967.50** for someone with 12 years of experience.

Final regression equation:

Salary = 9345.94 * YearsExperience + 26816.19


## Tech used

- Python
- NumPy
- Pandas
- Matplotlib
- scikit-learn

## How to run

pip install numpy pandas matplotlib scikit-learn
python simple_linear_regression.py
