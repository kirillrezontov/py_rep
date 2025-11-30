import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv("anime-dataset-2023.csv", usecols=["Name", "Score", "Genres"])
df=df[(df["Score"]!="UNKNOWN")&(df["Genres"]!="UNKNOWN")&(df["Name"]!="UNKNOWN")]
df["Score"] = df["Score"].astype(float)
total=df["Score"].count()
df["Genres"]=df["Genres"].str.split(", ")
df=df.explode("Genres")
ds=(df.groupby("Genres")["Score"].count()/total).sort_values(ascending=False).head(6).reset_index()
df=df[df["Genres"].isin(ds["Genres"])].sort_values("Score", ascending=False).groupby("Genres")["Name"].apply(list)
df=df.apply(lambda x:x[:(len(x)//4)])
ans=df.to_dict()
for i in ans:
    ans[i]=pd.Series(ans[i]).explode().str.split(r"[^a-zA-Z]", regex=True).explode()
    ans[i]=ans[i][ans[i].str.len()>3].str.lower()
    ans[i]=ans[i].groupby(ans[i]).count().sort_values().tail(10)

fig, axs = plt.subplots(nrows=2, ncols=3)
for i, n in zip(ans,range(6)):
    axs[n//3, n%3].barh(ans[i].index,ans[i].values)
    axs[n//3, n%3].set_title(i)
plt.show()




