"""Nettoyage des données Beijing Multi-Site Air Quality (12 stations)."""
import zipfile
import pandas as pd

ZIP = "data/PRSA2017_Data_20130301-20170228.zip"
SORTIE = "data/air_quality_clean.csv"

# 1. Charger et réunir les 12 stations
with zipfile.ZipFile(ZIP) as z:
    fichiers = sorted(n for n in z.namelist() if n.endswith(".csv"))
    df = pd.concat([pd.read_csv(z.open(n)) for n in fichiers], ignore_index=True)

print("Fichiers :", len(fichiers))
print("Données brutes :", df.shape)
print("Doublons :", df.duplicated().sum())

# 2. Créer la date et trier dans l'ordre du temps
df["date"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
df = df.sort_values(["date", "station"])

# 3. Choisir les variables et la cible
features = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wd", "hour", "month", "station"]
target = "PM2.5"
data = df[["date"] + features + [target]]

# 4. Supprimer les lignes incomplètes
avant = len(data)
data = data.dropna()
print("Lignes supprimées :", avant - len(data))

# 5. Enregistrer
data.to_csv(SORTIE, index=False)
print("Données nettoyées :", data.shape)