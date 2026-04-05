"""
SenSante - Exploration du dataset patients_dakar.csv
Lab 1 : Git, Python et Structure Projet
"""
import pandas as pd

df = pd.read_csv("data/patients_dakar.csv")

print("=" * 50)
print("SENSANTE - Exploration du dataset")
print("=" * 50)

print(f"\nNombre de patients : {len(df)}")
print(f"Nombre de colonnes : {df.shape[1]}")
print(f"Colonnes : {list(df.columns)}")

print(f"\n--- 5 premiers patients ---")
print(df.head())

print(f"\n--- Statistiques descriptives ---")
print(df.describe().round(2))

print(f"\n--- Repartition des diagnostics ---")
for diag, count in df["diagnostic"].value_counts().items():
    print(f"  {diag:12s} : {count:3d} patients ({count/len(df)*100:.1f}%)")

print(f"\n--- Temperature moyenne par diagnostic ---")
for diag, temp in df.groupby("diagnostic")["temperature"].mean().items():
    print(f"  {diag:12s} : {temp:.1f} C")

print(f"\n{'='*50}")
print("Exploration terminee !")
print("Prochain lab : entrainer un modele ML")
print(f"{'='*50}")
