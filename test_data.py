import pandas as pd

df = pd.read_csv("data/raw/flipkart_com-ecommerce_sample.csv")
print(df.shape)
print(df.columns.tolist())
print(df.head(3))
print(df.isnull().sum())