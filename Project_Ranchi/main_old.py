#To run the program use python .\main.py
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

#1.Load the data
housing=pd.read_excel("housing.csv.xlsx")
# print(data)

#2.Create a stratified test based on income category
housing["income_cat"]=pd.cut(housing["median_income"],
                                  bins=[0,1.5,3,4.5,6,np.inf],
                                  labels=[1,2,3,4,5])

split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
for train_index,test_index in split.split(housing,housing["income_cat"]):
    strat_train_set=housing.loc[train_index].drop("income_cat",axis=1)
    strat_test_set=housing.loc[test_index].drop("income_cat",axis=1)

#working on stratified train set
housing=strat_train_set.copy()


#3.Separate features and labels
housing_labels=housing["median_income"].copy()
housing=housing.drop("median_income",axis=1)

# print(housing,housing_labels)

#4.Separate numerical and Categorical columns
num_attributes=housing.drop("ocean_proximity",axis=1).columns.tolist()
cat_attributes=["ocean_proximity"]

#5.Pipelines
num_pipeline=Pipeline([
   ("imputer",SimpleImputer(strategy="median")),
   ("scaler",StandardScaler())
])
cat_pipeline=Pipeline([
    ("encoder",OneHotEncoder(handle_unknown="ignore"))
])
 

#Categorcial pipleines using ColumnTransformer
full_pipeline=ColumnTransformer([
    ("num",num_pipeline,num_attributes),
    ("cat",cat_pipeline,cat_attributes)
])


#6.Transform the data
housing_prepared_data=full_pipeline.fit_transform(housing)
print(housing_prepared_data.shape)




#7.Train the model

#Linear regression
lin_reg=LinearRegression()
lin_reg.fit(housing_prepared_data,housing_labels)
lin_pred=lin_reg.predict(housing_prepared_data)
# lin_rmse=root_mean_squared_error(housing_labels,lin_pred)
# print(lin_rmse)
lin_rmses=-cross_val_score(lin_reg,housing_prepared_data,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(pd.Series(lin_rmses).describe())

#Decision Tree Regession
dec_reg=DecisionTreeRegressor()
dec_reg.fit(housing_prepared_data,housing_labels)
dec_pred=dec_reg.predict(housing_prepared_data)
# dec_rmse=root_mean_squared_error(housing_labels,dec_pred)
# print(dec_rmse)
dec_rmses=-cross_val_score(dec_reg,housing_prepared_data,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(pd.Series(dec_rmses).describe())

#Random forest Regession
ran_reg=RandomForestRegressor()
ran_reg.fit(housing_prepared_data,housing_labels)
ran_pred=ran_reg.predict(housing_prepared_data)
# ran_rmse=root_mean_squared_error(housing_labels,ran_pred)
# print(ran_rmse)
ran_rmses=-cross_val_score(ran_reg,housing_prepared_data,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(pd.Series(ran_rmses).describe())
