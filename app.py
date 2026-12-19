import calendar
from datetime import date
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "task5_booking_pipeline.joblib"
DATA_PATH = ROOT / "data" / "processed" / "hotel_clean.csv"
BAND_EDGES = np.linspace(0, 1, 6)
BAND_LABELS = ["0.0 - 0.2", "0.2 - 0.4", "0.4 - 0.6", "0.6 - 0.8", "0.8 - 1.0"]

st.set_page_config(page_title="Hotel Cancellation Risk Manager", layout="wide")


def dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def engineer(frame):
    frame = frame.copy()
    frame["total_nights"] = frame["stays_in_weekend_nights"] + frame["stays_in_week_nights"]
    frame["total_guests"] = frame[["adults", "children", "babies"]].sum(axis=1)
    frame["is_weekend_heavy"] = (frame["stays_in_weekend_nights"] > frame["stays_in_week_nights"]).astype(int)
    frame["country"] = frame["country"].fillna("Unknown")
    frame["agent"] = frame["agent"].fillna(0).astype(float).astype(int).astype(str)
    return frame


def load_split():
    data = pd.read_csv(DATA_PATH)
    data["arrival_date"] = pd.to_datetime(
        data["arrival_date_year"].astype(str) + "-" + data["arrival_date_month"] + "-" + data["arrival_date_day_of_month"].astype(str),
        format="%Y-%B-%d",
    )
    data = engineer(data).sort_values("arrival_date")
    cut = data["arrival_date"].quantile(0.8)
    return data[data["arrival_date"] < cut], data[data["arrival_date"] >= cut]


@st.cache_resource(show_spinner="Loading model")
def load_assets():
    model = joblib.load(MODEL_PATH)
    columns = list(model.feature_names_in_)
    train, test = load_split()
    preprocessor = model[0]
    classifier = model[-1]
    names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    categories = {}
    for name, transformer, cols in preprocessor.transformers_:
        if name == "cat":
            for column, values in zip(cols, transformer.categories_):
                categories[column] = [str(value) for value in values]
    if not isinstance(classifier, LogisticRegression):
        return model, columns, None, names, None, categories, None, None, len(test)
    background = train.sample(100, random_state=42)[columns]
    explainer = shap.LinearExplainer(classifier, dense(preprocessor.transform(background)))
    sample = test.sample(500, random_state=42)[columns]
    global_values = explainer.shap_values(dense(preprocessor.transform(sample)))
    global_importance = pd.Series(np.abs(global_values).mean(axis=0), index=names).nlargest(10)
    x_test = test[columns]
    y_test = test["is_canceled"].to_numpy()
    scores = model.predict_proba(x_test)[:, 1]
    predicted = model.predict(x_test)
    test_metrics = pd.DataFrame(
        {
            "Accuracy": [accuracy_score(y_test, predicted)],
            "Precision": [precision_score(y_test, predicted)],
            "Recall": [recall_score(y_test, predicted)],
            "F1": [f1_score(y_test, predicted)],
            "ROC-AUC": [roc_auc_score(y_test, scores)],
        },
        index=["Logistic Regression"],
    )
    bands = pd.cut(scores, BAND_EDGES, labels=BAND_LABELS, include_lowest=True)
    score_bands = (
        pd.DataFrame({"band": bands, "actual": y_test})
        .groupby("band", observed=False)
        .agg(**{"Bookings": ("actual", "size"), "Share canceled": ("actual", "mean")})
        .reset_index()
        .rename(columns={"band": "Score range"})
    )
    return model, columns, explainer, names, global_importance, categories, test_metrics, score_bands, len(test)


def agent_sort_key(value):
    return int(value) if value.isdigit() else -1


def default_index(options, preferred):
    return options.index(preferred) if preferred in options else 0


def risk_band(score, score_bands):
    index = int(np.searchsorted(BAND_EDGES[1:-1], score, side="left"))
    return score_bands.iloc[index]


def explain_booking(row, model, explainer, names):
    encoded = dense(model[0].transform(row))
    values = explainer.shap_values(encoded)[0]
    contributions = pd.Series(values, index=names)
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(8)
    return top.iloc[::-1]


def plot_contributions(series, title):
    figure, axis = plt.subplots(figsize=(7, 3.6))
    colors = ["#d62728" if value > 0 else "#1f77b4" for value in series.values]
    axis.barh(series.index, series.values, color=colors)
    axis.axvline(0, color="grey", linewidth=0.8)
    axis.set_xlabel("Effect on log-odds of cancellation")
    axis.set_title(title)
    figure.tight_layout()
    return figure


def validate(values):
    errors = []
    if values["adults"] < 1:
        errors.append("The booking needs at least one adult.")
    if values["total_nights"] < 1:
        errors.append("The stay must be at least one night.")
    if values["babies"] > values["adults"]:
        errors.append("There cannot be more babies than adults.")
    if values["is_repeated_guest"] == 0 and (
        values["previous_cancellations"] > 0 or values["previous_bookings_not_canceled"] > 0
    ):
        errors.append("A guest with previous bookings must be marked as a repeated guest.")
    return errors


model, columns, explainer, names, global_importance, categories, test_metrics, score_bands, test_size = load_assets()

if explainer is None:
    st.error("This app supports the Logistic Regression pipeline only. The saved model is a different type.")
    st.stop()

st.title("Hotel Cancellation Risk Manager")
st.caption("Enter the booking details to get a cancellation risk score and the reasons behind it.")
st.caption("The model was trained on bookings from 2015 to April 2017, so scores for other dates are less reliable.")

predict_tab, model_tab = st.tabs(["Predict", "About the model"])

with predict_tab:
    with st.form("booking_form"):
        left, middle, right = st.columns(3)

        with left:
            st.subheader("Stay")
            hotel = st.selectbox("Hotel", categories["hotel"])
            arrival = st.date_input("Arrival date", value=date.today())
            lead_time = st.number_input("Lead time (days before arrival)", min_value=0, max_value=750, value=60)
            weekend_nights = st.number_input("Weekend nights", min_value=0, max_value=20, value=1)
            week_nights = st.number_input("Week nights", min_value=0, max_value=50, value=2)
            meal = st.selectbox("Meal plan", categories["meal"], index=default_index(categories["meal"], "BB"))
            room = st.selectbox("Reserved room type", categories["reserved_room_type"])

        with middle:
            st.subheader("Guests")
            adults = st.number_input("Adults", min_value=0, max_value=4, value=2)
            children = st.number_input("Children", min_value=0, max_value=3, value=0)
            babies = st.number_input("Babies", min_value=0, max_value=2, value=0)
            country = st.selectbox("Country", categories["country"], index=default_index(categories["country"], "PRT"))
            customer_type = st.selectbox(
                "Customer type", categories["customer_type"], index=default_index(categories["customer_type"], "Transient")
            )
            repeated = st.checkbox("Repeated guest")
            previous_cancellations = st.number_input("Previous cancellations", min_value=0, max_value=30, value=0)
            previous_kept = st.number_input("Previous bookings not canceled", min_value=0, max_value=80, value=0)

        with right:
            st.subheader("Booking")
            market_segment = st.selectbox(
                "Market segment", categories["market_segment"], index=default_index(categories["market_segment"], "Online TA")
            )
            channel = st.selectbox(
                "Distribution channel", categories["distribution_channel"], index=default_index(categories["distribution_channel"], "TA/TO")
            )
            deposit = st.selectbox("Deposit type", categories["deposit_type"])
            agents = sorted(categories["agent"], key=agent_sort_key)
            agent = st.selectbox(
                "Agent ID", agents, index=default_index(agents, "9"), format_func=lambda a: "0 (no agent)" if a == "0" else a
            )
            has_company = st.checkbox("Booked through a company")
            adr = st.number_input("Average daily rate (ADR)", min_value=0.0, max_value=520.0, value=100.0, step=1.0)
            waiting = st.number_input("Days in waiting list", min_value=0, max_value=400, value=0)
            requests = st.number_input("Special requests", min_value=0, max_value=5, value=0)

        submitted = st.form_submit_button("Predict cancellation risk", type="primary")

    if submitted:
        values = {
            "hotel": hotel,
            "lead_time": int(lead_time),
            "arrival_date_month": calendar.month_name[arrival.month],
            "arrival_date_week_number": int(arrival.isocalendar()[1]),
            "arrival_date_day_of_month": int(arrival.day),
            "stays_in_weekend_nights": int(weekend_nights),
            "stays_in_week_nights": int(week_nights),
            "adults": int(adults),
            "children": float(children),
            "babies": int(babies),
            "meal": meal,
            "country": country,
            "market_segment": market_segment,
            "distribution_channel": channel,
            "is_repeated_guest": int(repeated),
            "previous_cancellations": int(previous_cancellations),
            "previous_bookings_not_canceled": int(previous_kept),
            "reserved_room_type": room,
            "deposit_type": deposit,
            "agent": agent,
            "days_in_waiting_list": int(waiting),
            "customer_type": customer_type,
            "adr": float(adr),
            "total_of_special_requests": int(requests),
            "has_company": int(has_company),
        }
        values["total_nights"] = values["stays_in_weekend_nights"] + values["stays_in_week_nights"]
        values["total_guests"] = values["adults"] + values["children"] + values["babies"]
        values["is_weekend_heavy"] = int(values["stays_in_weekend_nights"] > values["stays_in_week_nights"])

        problems = validate(values)
        if problems:
            for problem in problems:
                st.error(problem)
        else:
            row = pd.DataFrame([values])[columns]
            score = float(model.predict_proba(row)[0, 1])
            band = risk_band(score, score_bands)

            first, second = st.columns([1, 2])
            with first:
                st.metric("Cancellation risk score", f"{score:.0%}")
                st.progress(min(max(score, 0.0), 1.0))
                level = "High" if score >= 0.6 else "Medium" if score >= 0.4 else "Low"
                st.write(f"**Risk level:** {level}")
                st.info(
                    f"In test data, {band['Share canceled']:.1%} of bookings with a score in the "
                    f"{band['Score range']} range were actually canceled."
                )
                st.caption("This is a risk score, not a calibrated probability.")
            with second:
                contributions = explain_booking(row, model, explainer, names)
                st.pyplot(plot_contributions(contributions, "Why this score (top factors)"))
                st.caption("Red bars raise the risk, blue bars lower it.")

with model_tab:
    st.subheader("Selected model: Logistic Regression")
    st.write("Chosen by the highest mean validation F1 with time-ordered cross-validation.")
    st.write(f"Test results on {test_size:,} later bookings")
    st.dataframe(test_metrics.style.format("{:.4f}"))
    st.write("How often bookings were canceled in each score range (test data)")
    st.dataframe(score_bands.style.format({"Share canceled": "{:.1%}"}), hide_index=True)
    st.write("Most important features overall (mean absolute SHAP value on 500 test bookings)")
    st.pyplot(plot_contributions(global_importance.iloc[::-1], "Global feature importance"))