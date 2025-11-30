import pandas as pd
import matplotlib.pyplot as plt
df=pd.read_csv("anime-dataset-2023.csv", usecols=["Score", "Genres"])
df=df[(df["Score"]!="UNKNOWN")&(df["Genres"]!="UNKNOWN")]
df["Genres_"]=df["Genres"].split(", ")
ds=pd.DataFrame({"Genres": list(set((", ".join(df["Genres"]).split(", "))))})
ds["M"]=0.
for i in ds["Genres"]:
    ds.loc[ds["Genres"]==i,"M"]=df[df["Genres"].str.contains(i)]["Score"].astype(float).mean()
print(ds.sort_values("M", ascending=False).head(10))
f=ds.sort_values("M").tail(10)
plt.barh(f["Genres"],f["M"])
plt.show()
