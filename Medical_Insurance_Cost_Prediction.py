


## Predictiong Cost of Medical Insurance

# ### Importing all the dependencies



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error




# loading dataset
insurance_data = pd.read_csv("insurance.csv")

# show dataset
insurance_data.head()

# show number of rows and columns
insurance_data.shape

# information of data
insurance_data.info()

# checking missing values
insurance_data.isnull().sum()

# sex group
insurance_data["sex"].value_counts()

# children group
insurance_data["children"].value_counts()

# smoker vs non smoker group
insurance_data["smoker"].value_counts()

# region group
insurance_data["region"].value_counts()

# statistical measures 
insurance_data.describe()

#Visualisation


# distribution of age
sns.set()
plt.figure(figsize = (8,8))
sns.displot(insurance_data['age'], kde = True)

plt.title("Age Distribution")
plt.show()

# distribution of gender
plt.figure(figsize = (5, 5))
sns.countplot(x = "sex", data = insurance_data)
plt.title("Sex Distribution")
plt.show()

# distribution of BMI data
sns.set()
plt.figure(figsize = (8,8))
sns.displot(insurance_data['bmi'], kde = True)
#sns.distplot(insurance_data['age'])
plt.title("BMI Distribution")
plt.show()

# distribution children number
plt.figure(figsize = (5, 5))
sns.countplot(x = "children", data = insurance_data)
plt.title("Number of Childerns Distribution")
plt.show()

# distribution smoke
plt.figure(figsize = (5, 5))
sns.countplot(x = "smoker", data = insurance_data)
plt.title("Smomker Non Smoker Distribution")
plt.show()

# distribution region
plt.figure(figsize = (5, 5))
sns.countplot(x = "region", data = insurance_data)
plt.title("Region Distribution")
plt.show()

# distribution of charges(insurance cost)
sns.set()
plt.figure(figsize = (8,8))
sns.displot(insurance_data['charges'], kde = True)
#sns.distplot(insurance_data['age'])
plt.title("Charges Distribution")
plt.show()


# encoding categorical data

# sex
insurance_data.replace({"sex": {"male": 1, "female": 0}}, inplace = True)

# smoker
insurance_data.replace({"smoker": {"yes": 1, "no": 0}}, inplace = True)

#region
insurance_data.replace({"region": {"southeast": 0, "southwest": 1, "northeast": 2, "northwest": 3}}, inplace = True)

insurance_data



X = insurance_data.drop(columns = "charges", axis = 1)
Y = insurance_data["charges"]

print(X)
print(Y)

# ### Split Train and Test data


X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 2)

print("Total data: ", X.shape)
print("Train data: ", X_train.shape)
print("Test data: ", X_test.shape)

print(X_train)
print(Y_train)


model = LinearRegression()

model.fit(X_train, Y_train)

#Model Evaluation


# trainning data
X_train_prediction = model.predict(X_train)

# R squered value
r2_score_train = r2_score(X_train_prediction, Y_train)

# MSE error
mse_loss_train = mean_squared_error(X_train_prediction, Y_train)

print("MSE loss: ", mse_loss_train)
print("R Squared Value: ", r2_score_train)

m, b = np.polyfit(Y_train, X_train_prediction, 1)

# train data plot
plt.scatter(Y_train, X_train_prediction)
plt.xlabel("Actual Cost")
plt.ylabel("Predicted Cost")
plt.title("Actual vs Prediction on Train data")
plt.plot(Y_train, m*Y_train + b, color = "red")
plt.legend(["Prediction", 'Regression Line: y = {:.2f}x + {:.2f}'.format(m, b)])
plt.show()

# test data
X_test_prediction = model.predict(X_test)

# R squered value
r2_score_test = r2_score(X_test_prediction, Y_test)

# MSE error
mse_loss_test = mean_squared_error(X_test_prediction, Y_test)

print("MSE loss: ", mse_loss_test)
print("R Squared Value: ", r2_score_test)

m, b = np.polyfit(Y_test, X_test_prediction, 1)

# test data plot
plt.scatter(Y_test, X_test_prediction)
plt.xlabel("Actual Cost")
plt.ylabel("Predicted Cost")
plt.title("Actual vs Prediction on Test data")
plt.plot(Y_test, m*Y_test + b, color = "red")
plt.legend(["Prediction", 'Regression Line: y = {:.2f}x + {:.2f}'.format(m, b)])
plt.show()

Y_test_list = list(Y_test)

# more green better prediction
plt.plot(Y_test_list, color = "blue", label = "Actual Value")
plt.plot(X_test_prediction, color = "green", label = "Predicted Value")
plt.title("Actual vs Prediction on Test data")
plt.xlabel("Number of values")
plt.ylabel("Predicted Cost")
plt.legend()
plt.show()

# ### Predictive System


sample = X_test.iloc[0].values
sample

Y_test.iloc[0]

input_data = sample

# reshape the numpy array as we're predicting for one instance
input_data_reshaped = input_data.reshape(1,-1)

prediction = model.predict(input_data_reshaped)
print("Predicted Cost: ", prediction[0])