import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("anime-dataset-2023.csv", usecols=["Score", "Name"])
df=df[(df["Score"]!="UNKNOWN")&(df["Name"]!="UNKNOWN")]
df=df.assign(Score=df["Score"].astype(float))
df["Name"]=df["Name"].str.split(r"[^a-zA-Z]", regex=True)
df=df.explode("Name")
df=df[df["Name"].str.len()>3]
ds=df.groupby("Name")["Score"].sum().sort_values(ascending = False).head(30)
print(ds)
plt.bar(ds.index, ds.values)
plt.xticks(rotation=40)
plt.show()