import requests
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.title("bièreees")

start_date = st.date_input("Date de début", value=pd.to_datetime("1980-01-01"))

end_date = st.date_input("Date de fin", value=pd.to_datetime("1985-12-31"))

if st.button("predire"):

    response = requests.get("http://localhost:8000/bieres",
        params={
            "start_date": start_date,
            "end_date": end_date
        }
    )

    data = response.json()

    dates = pd.to_datetime(data["dates"])

    plt.figure(figsize=(12,5))

    plt.plot(
        dates,
        data["real"],
        label="Réel"
    )

    plt.plot(
        dates,
        data["forecast"],
        "--",
        label="Prévision"
    )

    plt.legend()

    st.pyplot(plt)