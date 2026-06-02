import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pmdarima as pm

# Étape 3 : Générer des séries chronologiques mensuelles synthétiques

periods = 120
time_index = pd.date_range("2015-01-01", periods=periods, freq="ME")
trend = np.linspace(50, 120, periods)
season = 10 * np.sin(2 * np.pi * time_index.month / 12)
noise = np.random.normal(0, 5, periods)

ts = trend + season + noise

# Étape 4 : Créer un DataFrame

data = pd.DataFrame({"Date": time_index, "Value": ts})
data.set_index("Date", inplace=True)
print(data.head())

# Étape 5 : Visualiser la série temporelle brute

plt.figure(figsize=(12,5))
plt.plot(data.Value)
plt.title("Time Series Plot")
plt.xlabel("Time")
plt.ylabel("Value")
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

train = data.Value_clean[:-12]
test  = data.Value_clean[-12:]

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

forecast = model.predict(n_periods=12)
forecast = pd.Series(forecast, index=test.index)

plt.figure(figsize=(12,5))
plt.plot(train, label='Training Data')
plt.plot(test, label='Actual Values', linewidth=2)
plt.plot(forecast, label='Forecasted Values', linestyle="--")
plt.title("Forecast vs Actual")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
plt.grid(True)
plt.show()