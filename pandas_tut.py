import pandas as pd
import matplotlib.pyplot as plt
df=pd.read_csv("anime-dataset-2023.csv", usecols=["Name", "Score", "Genres"])
df=df[(df["Genres"]!="UNKNOWN")]
total=df["Score"].count()
df["Genres"]=df["Genres"].str.split(", ")
df=df.explode("Genres")
ds=(df.groupby("Genres")["Score"].count()/total).sort_values(ascending=False)
ans=pd.DataFrame({"Genres":ds.index, "Mean":ds.values})
print(ans)
plt.bar(ds.index, ds.values)
plt.xticks(rotation=40)
plt.show()
