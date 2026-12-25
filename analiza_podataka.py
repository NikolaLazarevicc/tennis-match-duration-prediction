import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb

from funkcije import *


df = pd.read_csv("data/atp_matches_2020_2024_ocisceni.csv")

print(df.shape)
print(df.head())
df.info()

print(df.isnull().sum())
print(df.describe())

plt.figure(figsize=(10, 5))

plt.hist(df["minutes"], bins=30)

plt.xlabel("Trajanje meča (minuti)")
plt.ylabel("Broj mečeva")
plt.title("Distribucija trajanja teniskih mečeva")

plt.grid(axis="y")
plt.show()

print("BROJ MECEVA PO PODLOZI:\n")
print(df["surface"].value_counts())

print("BROJ MECEVA PO NIVOU TURNIRA:\n")
print(df["tourney_level"].value_counts())

print("BROJ MECEVA PO RUNDI:\n")
print(df["round"].value_counts())

print("PROSECNO TRAJANJE MECEVA PO PODLOZI:\n")
print(df.groupby("surface")["minutes"].mean())

print("PROSECNO TRAJANJE MECEVA PO BROJU SETOVA:\n")
print(df.groupby("best_of")["minutes"].mean())

print("PROSECNO TRAJANJE MECEVA PO STAROSTI PRVOG IGRACA:\n")

df["starosna_grupa"] = pd.cut(df["PLAYER_1_AGE"],bins=[15, 20, 25, 30, 35, 40, 50])
print(df.groupby("starosna_grupa", observed=True)["minutes"].mean())

print("BROJ MECEVA PO STAROSNIM GRUPAMA: \n")
print(df["starosna_grupa"].value_counts().sort_index())

print("PROSECNO TRAJANJE MECA PO STAROSTI DRUGOG IGRACA:\n")

df["starosna_grupa_2"] = pd.cut(df['PLAYER_2_AGE'], bins=[15,20,25,30,35,40,50])
print(df.groupby("starosna_grupa_2", observed=True)["minutes"].mean())

print("BROJ MECEVA PO STAROSNIM GRUPAMA DRUGOG IGRACA:\n")
print(df["starosna_grupa_2"].value_counts().sort_index())

df["rang_grupa_1"] = pd.cut(df["PLAYER_1_RANK"],bins=[0, 10, 50, 100, 500, float("inf")],labels=["1-10", "11-50", "51-100", "101-500", "500+"])

print("\nPROSECNO TRAJANJE MECEVA PO RANGU PRVOG IGRACA:\n")
print(df.groupby("rang_grupa_1", observed=True)["minutes"].mean())

print("\nBROJ MECEVA PO RANGU PRVOG IGRACA:\n")
print(df["rang_grupa_1"].value_counts().sort_index())

df["rang_grupa_2"] = pd.cut(df["PLAYER_2_RANK"],bins=[0, 10, 50, 100, 500, float("inf")],labels=["1-10", "11-50", "51-100", "101-500", "500+"])

print("\nPROSECNO TRAJANJE MECEVA PO RANGU DRUGOG IGRACA:")
print(df.groupby("rang_grupa_2", observed=True)["minutes"].mean())

print("\nBROJ MECEVA PO RANGU DRUGOG IGRACA:")
print(df["rang_grupa_2"].value_counts().sort_index())

print("\nPROSECNO TRAJANJE MECEVA PO NIVOU TURNIRA:")
print(df.groupby("tourney_level")["minutes"].mean())

print("\nBROJ MECEVA PO NIVOU TURNIRA:")
print(df["tourney_level"].value_counts())

print("\nPROSECNO TRAJANJE MECEVA PO RUNDI:")
print(df.groupby("round")["minutes"].mean())

print("\nBROJ MECEVA PO RUNDI:")
print(df["round"].value_counts())

prosek_po_podlozi = df.groupby("surface")["minutes"].mean()

prosek_po_podlozi.plot(kind="bar", figsize=(8, 5))

plt.xlabel("Podloga")
plt.ylabel("Prosečno trajanje (minuti)")
plt.title("Prosečno trajanje mečeva po podlozi")
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.show()

prosek_po_setovima = df.groupby("best_of")["minutes"].mean()

prosek_po_setovima.plot(kind="bar", figsize=(8, 5))

plt.xlabel("Maksimalan broj setova")
plt.ylabel("Prosečno trajanje (minuti)")
plt.title("Prosečno trajanje mečeva prema formatu")
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.show()


print("\nKORELACIJA NUMERICKIH PROMENLJIVIH SA TRAJANJEM MECA:")

korelacije = df.drop(columns=["tourney_date"]).corr(numeric_only=True)

print(korelacije["minutes"].sort_values(ascending=False))

numericke_prom = df.select_dtypes(include=np.number).drop(columns=["tourney_date", "minutes"])

perfect_collinearity_assumption(numericke_prom)

Q1 = df["minutes"].quantile(0.25)
Q3 = df["minutes"].quantile(0.75)

IQR = Q3 - Q1

donja_granica = Q1 - 1.5 * IQR
gornja_granica = Q3 + 1.5 * IQR

ekstremne_vrednosti = df[(df["minutes"] < donja_granica) | (df["minutes"] > gornja_granica)]

print("\nANALIZA EKSTREMNIH VREDNOSTI - IQR:")
print("Donja granica:", donja_granica)
print("Gornja granica:", gornja_granica)
print("Broj ekstremnih vrednosti:", len(ekstremne_vrednosti))

prosek = df["minutes"].mean()
standardna_devijacija = df["minutes"].std()

z_score = (df["minutes"] - prosek) / standardna_devijacija

ekstremne_z = df[abs(z_score) > 3]

print("\nANALIZA EKSTREMNIH VREDNOSTI - Z-SCORE:")
print("Broj ekstremnih vrednosti:", len(ekstremne_z))

print("PLAYER 1:")
print(df["PLAYER_1_HT"].describe())

print("\nPLAYER 2:")
print(df["PLAYER_2_HT"].describe())

df["godina"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d").dt.year

print("\nBROJ MECEVA PO GODINAMA:")
print(df["godina"].value_counts().sort_index())

print("\nPROSECNO TRAJANJE MECEVA PO GODINAMA:")
print(df.groupby("godina")["minutes"].mean())