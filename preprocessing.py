import pandas as pd
from sklearn.preprocessing import LabelEncoder 
df = pd.read_csv("Dataset\Telco-Customer-Churn.csv")



df.drop(columns=["customerID"],inplace=True)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"],errors="coerce")
df.dropna(subset=["TotalCharges"],inplace=True)

df = pd.get_dummies(
    df, 
    columns=['InternetService', 'PaymentMethod','Contract'], 
    drop_first=True, 
    dtype=int,
)

for col in df.select_dtypes(include=["str"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    

print(df.info())
print(df.shape)
print(df.head())

df.to_csv('Cleaned_Dataset\\telco_cleaned.csv', index=False)

