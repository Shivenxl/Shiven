import pandas as pd

housing = pd.read_csv("housing.csv")
input_df = pd.read_csv("input.csv")

merged = pd.merge(housing, input_df, on=["longitude", "latitude"], how="inner", suffixes=("_Actual", "_Predicted"))

merged["Difference"] = merged["median_house_value_Actual"] - merged["median_house_value_Predicted"]
merged["Abs_Error"] = merged["Difference"].abs()
merged["Percent_Error_%"] = ((merged["Abs_Error"] / merged["median_house_value_Actual"]) * 100).round(2)

result = merged[["longitude", "latitude", "median_house_value_Actual", "median_house_value_Predicted", "Difference", "Abs_Error", "Percent_Error_%"]].rename(columns={"median_house_value_Actual": "Actual_Housing_Price", "median_house_value_Predicted": "Predicted_Input_Price"})

result.to_csv("comparison.csv", index=False)

print(f"Total rows compared: {len(result)}")
print(result.head(10).to_string())
