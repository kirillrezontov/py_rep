import pandas as pd
import matplotlib.pyplot as plt
df=pd.read_csv("anime-dataset-2023.csv", usecols=["Name", "Score", "Genres"])
df=df[(df["Score"]!="UNKNOWN")&(df["Genres"]!="UNKNOWN")&(df["Name"]!="UNKNOWN")]
total=df["Score"].count()
df["Genres"]=df["Genres"].str.split(", ")
df=df.explode("Genres")
ds=(df.groupby("Genres")["Score"].count()/total).sort_values(ascending=False)
pop=pd.DataFrame({"Genres":ds.index, "Mean":ds.values}).head(7)
df=df[df["Genres"].str.contains(pop["Genres"].to_list())]
print(df)

