import pandas as pd

df = pd.read_csv("data/combined_aqi_data.csv")
print(df.columns.tolist())
