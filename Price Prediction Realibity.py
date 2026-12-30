import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
import joblib

MODEL_FILE="model.pkl"
PIPELINE_FILE="pipeline.pkl"

def build_pipeline(numerical_attributes, categorical_attributes):

    numerical_pipeline = Pipeline(
        [
            ("Imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        [
            ("Encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    full_pipeline=ColumnTransformer(
        [
            ("num" , numerical_pipeline , numerical_attributes) ,
            ("cat" , categorical_pipeline , categorical_attributes)
        ]
    )

    return full_pipeline

if not os.path.exists(MODEL_FILE):
    # We Will Train The Model
    data=pd.read_csv("housing.csv")

    data["income_category"] = pd.cut(
        data["median_income"], 
        bins=[0,1.5,3.0,4.5,6.0,np.inf], 
        labels=[1,2,3,4,5])

    split=StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index,test_index in split.split(data,data["income_category"]):
    
        test_data=data.loc[test_index].drop("income_category", axis=1)
    
        train_data = data.loc[train_index].drop("income_category", axis=1)

        test_data.to_csv("input.csv", index=False)

        print("input.csv created successfully!")
        print("Location:", os.path.abspath("input.csv"))

    data_labels = train_data["median_house_value"].copy()
    data_features = train_data.drop("median_house_value", axis=1)

    numerical_attributes=data_features.drop("ocean_proximity", axis=1).columns.to_list()
    categorical_attributes=["ocean_proximity"]


    pipeline = build_pipeline(numerical_attributes,categorical_attributes)
    data_prepared = pipeline.fit_transform(data_features)

    model = RandomForestRegressor(random_state=42)
    model.fit(data_prepared,data_labels)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model Is Trained\nCongrats ! ")
else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input.csv")
    print("Input columns:", input_data.columns.tolist())
    print("Expected columns:", pipeline.feature_names_in_.tolist())
    transformed_input = pipeline.transform(input_data)
    prediction=model.predict(transformed_input)
    input_data["median_house_value"] = prediction

    input_data.to_csv("output.csv", index=False)
    print("Inference Is Completed ! \nEnjoy Now :>")

    X_input = df.drop("median_house_value", axis=1)
    actual = df["median_house_value"]