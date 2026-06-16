import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pmdarima as pm


data = pd.read_csv("archive/monthly-beer-production-in-austr.csv")
print(data.head())
print(data.columns)

# Étape 4 : Créer un DataFrame
start_test = '1980-01-01'
end_test = '1985-01-01'
time_index = pd.date_range("1956-01-01", periods=len(data), freq="ME")
data = pd.DataFrame({"Value": data["Monthly beer production"].values}, index=time_index)
print(len(data))

# Étape 5 : Visualiser la série temporelle brute

plt.figure(figsize=(12,5))
plt.plot(data.Value)
plt.title("beer sales")
plt.xlabel("time")
plt.ylabel("sales")
plt.grid(True)
plt.show()

# Étape 6 : Gérer les valeurs manquantes

data.Value = data.Value.interpolate()

# Étape 7 : Détection et nettoyage des valeurs aberrantes (méthode du score z)

z = np.abs((data.Value - data.Value.mean()) / data.Value.std())
data["Value_clean"] = np.where(z > 3, data.Value.median(), data.Value)

# Étape 8 : Décomposition des séries temporelles

decomp = seasonal_decompose(data.Value_clean.dropna(), model="additive", period=12)
decomp.plot()
plt.show()

# Étape 9 : Entraînement automatique SARIMA

train = data.loc[:'1979-12-31', 'Value_clean']
test = data.loc[start_test:end_test, 'Value_clean']

model = pm.auto_arima(
    train,
    seasonal=True,
    m=12,
    trace=True,
    error_action="ignore",
    suppress_warnings=True
)

model.summary()

# Étape 10 : Prévision sur l’ensemble de test et représentation graphique des résultats

forecast = model.predict(n_periods=len(test))
forecast = pd.Series(forecast, index=test.index)

plt.figure(figsize=(14,6))

plt.plot(train, label="train")
plt.plot(test, label="réel", linewidth=2)
plt.plot(forecast, '--', label="prévision")

plt.axvline(pd.Timestamp("1980-01-01"),
            color='red',
            linestyle=':',
            label='début prévision')
plt.show()