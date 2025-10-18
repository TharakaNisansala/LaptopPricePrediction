import numpy as np
import pandas as pd

url = "laptop_price.csv"
data = pd.read_csv(url, encoding='latin1')

print(data.head())
print(data.shape)
print(data.isnull().sum())
print(data.info())

# ml model can understand only numerical values
print(data.head(4))

# recreate fields RAM and Weight
data['Ram'] = data['Ram'].str.replace('GB','').astype('int32')
data['Weight'] = data['Weight'].str.replace('kg','').astype('float32')

# check after recreated
print(data.info())

# columns which can affected price
# data.corr()['Price_euros']

# check count
print(data["Company"].value_counts())

# create logic for name field "other" if count is less than 10
def add_company(inp):
    if inp in ['Huawei','LG','Google','Fujitsu','Chuwi','Xiaomi','Vero','Microsoft','Razer','Mediacom','Samsung']:
        return 'other'
    else:
        return inp

data["Company"] = data["Company"].apply(add_company)

# after applying logic check count
print(data["Company"].value_counts())

# check how many categories
print(data["Product"].value_counts())

# we have 618 product columns so we can give up product field considering it will not affect

# check value count of typename field
print(data["TypeName"].value_counts())

# check value count of screeen resl.
print(data["ScreenResolution"].value_counts())

# create field as Touch Screen to check category
data["TouchScreen"] = data["ScreenResolution"].apply(lambda x: 1 if "Touchscreen" in x else 0)

# create field as Touch Screen to check category
data["Ips"] = data["ScreenResolution"].apply(lambda x: 1 if "IPS" in x else 0)

# check value count of Cpu
print(data["Cpu"].value_counts())

data["cpu_name"] = data["Cpu"].apply(lambda x:" ".join(x.split()[0:3]))
# check value count of cpu name
print(data["cpu_name"].value_counts())

def set_processor(name):
    if name in ["Intel Core i7","Intel Core i5","Intel Core i3"]:
        return name
    else:
        if name.split()[0] == "AMD":
            return "AMD"
        else:
            return "Other"

data["cpu_name"] = data["cpu_name"].apply(set_processor)
print(data["cpu_name"].value_counts())


# GPU
print(data["Gpu"].value_counts())

data["gpu_name"] = data["Gpu"].apply(lambda x:" ".join(x.split()[0:1]))
print(data["gpu_name"].value_counts())

#remove arm gpu record
data = data[data["gpu_name"] != "ARM"]

# check value count of OpSys
print(data["OpSys"].value_counts())

# create field as OpSys
def set_os(inp):
    if inp in ["Windows 10","Windows 10 S","Windows 7"]:
        return "Windows"
    elif inp in ["macOS","Mac OS X"]:
        return "Mac"
    elif inp == "Linux":
        return "Linux"  
    else:
        return "Other"
    
data["OpSys"] = data["OpSys"].apply(set_os)
print(data["OpSys"].value_counts())

# drop unwanted columns
data.drop(['Cpu','Gpu','Product','ScreenResolution','laptop_ID','Inches'], axis=1, inplace=True)

# test
print(data.head(16))

# encoding
data = pd.get_dummies(data)
print(data.shape) # data analysis part is over


# Model building

x = data.drop('Price_euros', axis=1) # we drop price column
y = data['Price_euros'] # we keep price column

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)

# check shape of data
print(x_train.shape)
print(x_test.shape)

#function to test what model is best
def model_accuracy(model):
    model.fit(x_train, y_train)
    acc = model.score(x_test, y_test)
    print(str(model) + " accuracy is: " + str(acc))

from sklearn.linear_model import LinearRegression
lr = LinearRegression()
model_accuracy(lr)

from sklearn.linear_model import Lasso
lasso = Lasso()
model_accuracy(lasso)

from sklearn.tree import DecisionTreeRegressor
dt = DecisionTreeRegressor()
model_accuracy(dt)

from sklearn.ensemble import RandomForestRegressor
rf = RandomForestRegressor()
model_accuracy(rf)


# we choose RandomForestRegressor as it has the best accuracy
from sklearn.model_selection import GridSearchCV

parameters = {'n_estimators': [10, 50, 100],'criterion': ['squared_error', 'absolute_error', 'poisson']}

grid_obj = GridSearchCV(estimator=rf,param_grid=parameters)

grid_fit = grid_obj.fit(x_train, y_train)

best_model = grid_fit.best_estimator_
print("Best model is: ", best_model)

# check accuracy of best model
print(best_model.score(x_test, y_test))

# model create as pickle file
import pickle 
with open('predictor.pickle','wb') as file:
    pickle.dump(best_model, file)

# to test we should know what are the columns
print(x_train.columns)


# create web app
# app.py