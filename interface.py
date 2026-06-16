import requests
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.title("bièreees")

start_date = st.date_input("date de début", value=pd.to_datetime("1980-01-01"))

end_date = st.date_input("date de fin", value=pd.to_datetime("1985-12-31"))

if st.button("predire"):

    response = requests.get("http://localhost:8000/bieres",
        params={
            "start_date": start_date,
            "end_date": end_date
        }
    )

    data = response.json()

    dates = pd.to_datetime(data["dates"])
    history_dates = pd.to_datetime(data["history_dates"])
    test_dates = pd.to_datetime(data["dates"])

    plt.figure(figsize=(12,5))

# vraie donnée bleu, fenetre verte, données predites rouges

    plt.plot(
        dates,
        data["vraies"],
        label="réel",
        color="green",
    )

    plt.plot(
        history_dates,
        data["history_values"],
        label="historique",
        color="blue"
    )

    plt.plot(
        dates,
        data["prédiction"],
        "--",
        label="prévision",
        color="red"
    )

    plt.legend()

    st.pyplot(plt)