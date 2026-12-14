import datetime as dt

import joblib
import pandas as pd
import streamlit as st

# Bookings with a predicted probability at or above this are flagged (chosen in 04_model.ipynb)
CUTOFF = 0.40


# ---------- Load the trained model (once, then reused) ----------

@st.cache_resource
def load_model():
    return joblib.load("models/cancellation_model.joblib")


model = load_model()

# Read the categories the model was trained on, so every dropdown only offers known values
prep = model.named_steps["prepare"]
category_cols = prep.transformers_[1][2]
category_options = {}
for col, values in zip(category_cols, prep.named_transformers_["categories"].categories_):
    category_options[col] = list(values)


# ---------- Helper functions ----------

def week_number(day):
    # Matches the dataset: weeks start on Sunday, and week 1 contains 1 January
    jan1_is_sunday = dt.date(day.year, 1, 1).weekday() == 6
    return int(day.strftime("%U")) + (0 if jan1_is_sunday else 1)


def count_nights(arrival, departure):
    # Matches the dataset: a night starting on a Sunday or Monday counts as a weekend night
    weekend, week = 0, 0
    day = arrival
    while day < departure:
        if day.weekday() in (6, 0):
            weekend += 1
        else:
            week += 1
        day += dt.timedelta(days=1)
    return weekend, week


# ---------- Page ----------

st.set_page_config(page_title="Hotel cancellation risk", page_icon="🏨")
st.title("Hotel booking cancellation risk")
st.write(
    "Enter the details of a booking on the day it is made, and the model estimates "
    "how likely it is to be cancelled."
)

with st.form("booking"):
    st.subheader("Stay")
    c1, c2, c3 = st.columns(3)
    today = dt.date.today()
    booking_date = c1.date_input("Booking made on", today)
    arrival = c2.date_input("Arrival", today + dt.timedelta(days=60))
    departure = c3.date_input("Departure", today + dt.timedelta(days=63))
    hotel = st.selectbox("Hotel", category_options["hotel"])

    st.subheader("Guests")
    c1, c2, c3 = st.columns(3)
    adults = c1.number_input("Adults", min_value=0, max_value=10, value=2)
    children = c2.number_input("Children", min_value=0, max_value=10, value=0)
    babies = c3.number_input("Babies", min_value=0, max_value=5, value=0)
    countries = category_options["country"]
    country = st.selectbox("Guest's country (3-letter code)", countries, index=countries.index("PRT"))

    st.subheader("Booking")
    c1, c2 = st.columns(2)
    market_segment = c1.selectbox("Market segment", category_options["market_segment"],
                                  index=category_options["market_segment"].index("Online TA"))
    distribution_channel = c2.selectbox("Distribution channel", category_options["distribution_channel"],
                                        index=category_options["distribution_channel"].index("TA/TO"))
    customer_type = c1.selectbox("Customer type", category_options["customer_type"],
                                 index=category_options["customer_type"].index("Transient"))
    agent = c2.selectbox("Travel agent ID", category_options["agent"],
                         format_func=lambda a: "No agent" if a == "0" else a)
    deposit_type = c1.selectbox("Deposit", category_options["deposit_type"])
    reserved_room_type = c2.selectbox("Room type", category_options["reserved_room_type"])
    meal = c1.selectbox("Meal plan", category_options["meal"],
                        help="BB = bed and breakfast, HB = half board, FB = full board, SC = no meals")
    adr = c2.number_input("Price per night (€)", min_value=0.0, max_value=600.0, value=100.0)
    special_requests = c1.number_input("Special requests", min_value=0, max_value=5, value=0)
    waiting_days = c2.number_input("Days on waiting list", min_value=0, max_value=400, value=0)
    has_company = st.checkbox("Paid by a company")

    st.subheader("Guest history")
    c1, c2, c3 = st.columns(3)
    repeated_guest = c1.checkbox("Has stayed before")
    previous_cancellations = c2.number_input("Previous cancellations", min_value=0, max_value=30, value=0)
    previous_kept = c3.number_input("Previous bookings kept", min_value=0, max_value=80, value=0)

    submitted = st.form_submit_button("Check cancellation risk")


# ---------- Prediction ----------

if submitted:
    if arrival < booking_date:
        st.error("The arrival date cannot be before the booking date.")
        st.stop()
    if departure <= arrival:
        st.error("The departure date must be after the arrival date.")
        st.stop()
    if adults + children + babies == 0:
        st.error("A booking needs at least one guest.")
        st.stop()

    weekend_nights, week_nights = count_nights(arrival, departure)

    # One row with exactly the columns the model was trained on
    booking = pd.DataFrame([{
        "lead_time": (arrival - booking_date).days,
        "arrival_date_week_number": week_number(arrival),
        "arrival_date_day_of_month": arrival.day,
        "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": week_nights,
        "adults": adults,
        "children": children,
        "babies": babies,
        "is_repeated_guest": int(repeated_guest),
        "previous_cancellations": previous_cancellations,
        "previous_bookings_not_canceled": previous_kept,
        "days_in_waiting_list": waiting_days,
        "adr": adr,
        "total_of_special_requests": special_requests,
        "has_company": int(has_company),
        "adr_unknown": 0,
        "hotel": hotel,
        "arrival_date_month": arrival.strftime("%B"),
        "arrival_weekday": arrival.strftime("%A"),
        "meal": meal,
        "country": country,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "reserved_room_type": reserved_room_type,
        "deposit_type": deposit_type,
        "agent": agent,
        "customer_type": customer_type,
    }])

    probability = model.predict_proba(booking)[0, 1]

    st.subheader("Result")
    st.metric("Chance of cancellation", f"{probability * 100:.0f}%")
    st.progress(float(probability))

    if probability >= CUTOFF:
        st.warning(
            "**Higher risk.** This booking is flagged as likely to be cancelled. "
            "Consider sending the guest a reminder before arrival."
        )
    else:
        st.success("**Lower risk.** This booking is not flagged.")

    st.caption(
        f"Bookings at or above {CUTOFF * 100:.0f}% are flagged. "
        f"Lead time: {(arrival - booking_date).days} days. "
        f"Nights: {weekend_nights + week_nights}."
    )


# ---------- About ----------

with st.expander("About this model"):
    st.markdown(
        """
- **Data:** 86,628 bookings from two hotels in Portugal, 2015–2017 (Hotel Booking Demand dataset,
  Antonio, Almeida and Nunes, 2019), after cleaning.
- **Model:** gradient boosting, using only information known on the day of booking.
- **Tested on 17,326 unseen bookings:** it caught 70% of cancellations, and 2 in 3 flagged bookings
  were actually cancelled (accuracy 82.4%).
- **Limitations:** trained on two Portuguese hotels from 2015–2017, so it may not transfer to other
  hotels or later years. Special requests and country may sometimes have been updated after booking.
"""
    )