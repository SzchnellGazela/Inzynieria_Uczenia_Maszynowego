
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Ustalenie głównego katalogu projektu
BASE_DIR = Path(__file__).resolve().parent.parent

# Wczytanie konfiguracji z pliku .env
load_dotenv(BASE_DIR / ".env")

DATA_PATH = BASE_DIR / os.getenv("DATA_PATH", "data/iris.csv")
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

# Wyświetlenie parametrów konfiguracyjnych
print("Parametry konfiguracyjne:")
print(f"Ścieżka do danych: {DATA_PATH}")
print(f"Wielkość zbioru testowego: {TEST_SIZE}")
print(f"Ziarno losowości: {RANDOM_SEED}")

# Wczytanie danych z pliku CSV
df = pd.read_csv(DATA_PATH)

# Pobranie nazw gatunków
iris = load_iris()
df["species"] = df["target"].map(
    dict(enumerate(iris.target_names))
)

# Eksploracja danych
print("\nPierwsze wiersze zbioru danych:")
print(df.head())

print("\nRozmiar zbioru danych:")
print(df.shape)

print("\nStatystyki opisowe:")
print(df.describe())

# Przygotowanie cech i etykiet
X = df[iris.feature_names]
y = df["target"]

# Podział danych
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=y
)

# Trenowanie modelu
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

print("\nRozmiar zbioru treningowego:")
print(X_train.shape)

print("\nRozmiar zbioru testowego:")
print(X_test.shape)

print("\nModel został poprawnie wytrenowany.")

# Ocena modelu
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
)

print("\nDokładność modelu:")
print(f"{accuracy:.2%}")

print("\nRaport klasyfikacji:")
print(report)

# Zapis wyników do pliku
output_path = BASE_DIR / "wyniki.txt"

with open(output_path, "w", encoding="utf-8") as file:
    file.write(f"Dokładność modelu: {accuracy:.2%}\n\n")
    file.write("Raport klasyfikacji:\n")
    file.write(report)

print("\nWyniki zapisano do pliku wyniki.txt.")
