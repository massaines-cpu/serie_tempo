from fastapi import FastAPI
import pandas as pd
import pmdarima as pm

app = FastAPI()

# Chargement des données au démarrage
data = pd.read_csv("archive/monthly-beer-production-in-austr.csv")

time_index = pd.date_range(
    "1956-01-01",
    periods=len(data),
    freq="ME"
)

df = pd.DataFrame(
    {"Value": data["Monthly beer production"].values},
    index=time_index
)

df["Value"] = df["Value"].interpolate()


@app.get("/forecast")
def forecast(start_date: str, end_date: str):

    train = df.loc[
        :pd.Timestamp(start_date) - pd.offsets.MonthEnd(1),
        "Value"
    ]

    test = df.loc[start_date:end_date, "Value"]

    model = pm.auto_arima(
        train,
        seasonal=True,
        m=12,
        suppress_warnings=True
    )

    pred = model.predict(n_periods=len(test))

    return {
        "dates": test.index.strftime("%Y-%m-%d").tolist(),
        "real": test.tolist(),
        "forecast": pred.tolist()
    }