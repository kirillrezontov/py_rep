import pandas as pd

df=pd.read_csv("anime-dataset-2023.csv", usecols=["Name","Score"])
df=df[(df["Score"]!="UNKNOWN")&(df["Name"]!="UNKNOWN")]
df=df.sort_values("Score", ascending=False).head(len(df)//4).reset_index(drop=True)
print(df)
df["Name"]=df["Name"].str.lower()
df["Name"]=df["Name"].str.split(r"[^a-zA-Z]")
df=df.explode("Name")
df=df[(df["Name"].str.len()>3)]
print(len(df),'\n',df["Name"].value_counts())