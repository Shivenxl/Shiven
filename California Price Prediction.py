# Libraries For Cleaning And Visualizing The Data
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit

# Libraries To Train and Test Models on the Training Set

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

# Library For Cross Validation

from sklearn.model_selection import cross_val_score

# 1. Loading The Dataset   

housing = pd.read_csv("housing.csv")

# 2. Creating A Stratified Test Set

housing["income_category"] = pd.cut(housing["median_income"],
                                  bins=[0,1.5,3.0,4.5,6.0,np.inf],
                                  labels=[1,2,3,4,5])

split=StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index, test_index in split.split(housing, housing["income_category"]):
    strat_train_set = housing.iloc[train_index].drop("income_category", axis=1)
    strat_test_set = housing.iloc[test_index].drop("income_category", axis=1)

# 3. Creating An Copy Of Training Data 

housing = strat_train_set.copy()

# 4. Working On Training Data 

# Seperate Features And Labels

housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

# Seperating Numerical And Categorical Columns

numerical_attributes=housing.drop("ocean_proximity", axis=1).columns.to_list()
categorical_attributes=["ocean_proximity"]

# 5. Making Pipeline For The Numerical Columns

numerical_pipeline = Pipeline([
    ("Imputer", SimpleImputer(strategy="median")),
    ("Scaler", StandardScaler())
])
# 6. Making Pipeline For The Categorical Columns

categorical_pipeline = Pipeline([
    ("One_Hot_Encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Constructing Full Pipeline

full_pipeline = ColumnTransformer([
    ("num",numerical_pipeline,numerical_attributes),
    ("cat",categorical_pipeline,categorical_attributes)
])

# Transforming The Data

housing_prepared = full_pipeline.fit_transform(housing)

# print(housing_prepared.shape) 

# 7. Training The Model

# I) Using Linear Regression Model

Linear_Regression = LinearRegression()
Linear_Regression.fit(housing_prepared,housing_labels)
Linear_Prediction = Linear_Regression.predict(housing_prepared)

Test_RMSE_LR=-cross_val_score(Linear_Regression, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)

print(pd.Series(Test_RMSE_LR).describe())

# count       10.000000
# mean     69204.322755
# std       2500.382157
# min      65318.224029
# 25%      67124.346106
# 50%      69404.658178
# 75%      70697.800632
# max      73003.752739

# Linear_RMSE = root_mean_squared_error(housing_labels, Linear_Prediction)

# print(f"The Root Mean Squared Error For Linear Regression Is : {Linear_RMSE}") 

# II) Using Decision Tree Model

Decision_Tree = DecisionTreeRegressor()
Decision_Tree.fit(housing_prepared,housing_labels)
Decision_Tree_Prediction = Decision_Tree.predict(housing_prepared)

Test_RMSE_DT=-cross_val_score(Decision_Tree, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)

print(pd.Series(Test_RMSE_DT).describe())

# count       10.000000
# mean     69111.032031
# std       2839.377298
# min      64018.801474
# 25%      67528.521326
# 50%      68902.284235
# 75%      71292.436722
# max      72980.388981

# Decision_Tree_RMSE = root_mean_squared_error(housing_labels, Decision_Tree_Prediction)

# print(f"The Root Mean Squared Error For Decision Tree Regressor Is : {Decision_Tree_RMSE}") 

# III) Using Random Forest Model

Random_Forest = RandomForestRegressor()
Random_Forest.fit(housing_prepared,housing_labels)
Random_Forest_Prediction = Random_Forest.predict(housing_prepared)

Test_RMSE_RF=-cross_val_score(Random_Forest, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)

print(pd.Series(Test_RMSE_RF).describe())

# count       10.000000
# mean     49384.853410
# std       2164.150641
# min      46076.252276
# 25%      47743.116707
# 50%      49070.604937
# 75%      50618.482513
# max      53068.371462

# Random_Forest_RMSE = root_mean_squared_error(housing_labels, Random_Forest_Prediction)
# print(f"The Root Mean Squared Error For Random Forest Regressor Is : {Random_Forest_RMSE}") 




