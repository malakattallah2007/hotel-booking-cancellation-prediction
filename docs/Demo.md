# Hotel booking cancellation demo

## Before presenting

Use the version of the project that contains `app.py` and `models/task5_booking_pipeline.joblib`. From the repository root, activate the project environment and run `python -m streamlit run app.py`. Open the lead time chart in notebook 05 and the **Predict** tab in the app. Allow about 90 seconds for the walkthrough.

Pre-fill the form using test booking 51880 from notebook 04, section 12.

| Section | Values |
| --- | --- |
| Stay | City Hotel, 12 August 2017, 102 days of lead time, 2 weekend nights, 2 week nights, meal SC, room A |
| Guests | 2 adults, 0 children, 0 babies, GBR, Transient, first visit, 0 previous cancellations and 0 previous kept bookings |
| Booking | Online TA, TA/TO, No Deposit, agent 9, no company, ADR 125, 0 waiting days and 0 special requests |

## 0 to 20 seconds | Show the lead time chart

“We wanted to help hotel staff decide which reservations to follow up on. At both hotels, bookings made further ahead canceled more often. The rate rose from about 6% for same-day bookings to 39% for bookings made over six months ahead.”

## 20 to 50 seconds | Predict one booking

Point to the arrival date and lead time, then click **Predict cancellation risk**.

“This guest booked four nights at City Hotel, 102 days before arrival. The model gives the booking a risk score of about 75%. Agent 9 and zero special requests push the score up. The bars explain the prediction. We know the guest canceled, but we cannot tell why.”

## 50 to 70 seconds | Explain the score

Point to the observed rate below the score. Open **About the model**.

“Among bookings in this score range, 54.2% actually canceled. We use the score to prioritize calls. We selected Logistic Regression because it had the highest average validation F1. On the test set it caught about three in four cancellations.”

## 70 to 90 seconds | Check an invalid entry

Return to **Predict**, set adults to 0 and submit. Point out the message asking for at least one adult. Restore 2 adults and submit again.

“The form checks the booking details before scoring. Staff can correct an entry and try again.”

## If asked about Random Forest

“Random Forest scored 0.6574 on test F1, compared with 0.6494 for Logistic Regression. We had already selected the model using validation F1. Logistic Regression also caught 368 more cancellations, at the cost of 923 extra false alarms.”
