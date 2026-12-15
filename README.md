# Hotel Booking Cancellation Prediction

About a quarter of hotel bookings end up cancelled. If a hotel knew on the day a booking is made how likely it is to be cancelled, it could plan ahead, for example by sending a reminder to guests who look likely to drop out.

This project builds that prediction in Python, from cleaning the raw data to a working web app.

**Try the app:** https://hotel-cancellation-risk-prediction.streamlit.app

Enter a booking's details and the app shows the chance that it will be cancelled. The app is on a free plan, so if nobody has used it for a while it goes to sleep. Click the button to wake it up and it will be ready in about a minute.

## What is in this repository

| File | What it contains |
|---|---|
| `01_first_look.ipynb` | A first look at the data: size, columns, missing values, first questions |
| `02_cleaning.ipynb` | Every cleaning step, each with the reason for it |
| `03_exploration.ipynb` | Six charts showing which booking details are linked to cancellation |
| `04_model.ipynb` | Choosing the inputs, comparing models, testing doubtful decisions and the final test |
| `app.py` | The web app |
| `models/cancellation_model.joblib` | The trained model the app uses |
| `requirements.txt` | Libraries the app needs |
| `Hotel-Cancellation-Report.pdf` | The full written report |

## The data

The data is the Hotel Booking Demand dataset: 119,390 bookings from two hotels in Portugal, a city hotel and a resort, for arrivals between July 2015 and August 2017. Each row is one booking, and a column called `is_canceled` says whether it was cancelled. No-shows count as cancellations.

Source: Antonio, N., de Almeida, A. and Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126. Published under the CC BY 4.0 licence. I used the copy shared by the TidyTuesday project.

The data file is not stored in this repository. It can be downloaded from https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv and saved as `data/hotel_bookings.csv`.

## Cleaning

- **Missing values.** An empty cell sometimes meant "none" and sometimes "unknown", so each column got its own decision. Empty `agent` became 0 (no agent), empty `country` became "Unknown", and the mostly empty `company` column became a simple yes/no column.
- **Duplicates.** 31,998 rows were exact copies of another row. Most came from groups and tour operators, and 63% of them were cancelled, which suggests blocks of rooms booked and cancelled together. They were removed so the same booking could not end up in both the training and the test data.
- **Impossible bookings.** Removed 166 bookings with no guests, one with a negative price, one at €5,400 a night (ten times the next highest price), and 591 bookings with zero nights.
- **Doubtful prices.** 432 bookings had a price of 0 with no clear reason. They were mostly from 2015 and from linked bookings, so the price was probably recorded elsewhere. I kept the bookings, cleared the price and added a column marking them.
- **Types and labels.** Agent IDs were stored as text, because they are labels and not amounts. The three arrival date columns were combined into one date, which gave a new "day of the week" column. Two labels that both mean "no meal" were merged.
- **Information that comes too late.** Some columns are only filled in after the booking, such as the final booking status and the room given at check-in. A model must not see these, because the hotel would not have them on the day of booking. They were kept for analysis but left out of the model.

After cleaning, 86,628 bookings remain and 27.7% of them were cancelled. Before cleaning the figure was 37.0%, and most of that difference came from the duplicate room blocks.

## What I found

The charts are in `03_exploration.ipynb`. 

1. **Lead time.** The further ahead a booking is made, the more likely it is to be cancelled. The rate is 8.5% for bookings made within a week of arrival and about 40% for bookings made more than six months ahead.
2. **Market segment.** Bookings through online travel agents are cancelled most often (35.5%). They are 59% of all bookings and account for about three-quarters of all cancellations.
3. **Special requests.** Guests who ask for things like a high floor or twin beds cancel less often: 33.5% with no requests and 17.2% with three.
4. **Deposit type.** Non-refundable bookings were cancelled 94.7% of the time. That is surprising, since these guests had paid in advance. 91% of them came from groups and tour operators, so they were probably rooms reserved and later released, rather than individual guests giving up their money.
5. **Previous cancellations.** Guests with exactly one earlier cancellation cancelled 76.4% of the time. But these were mostly corporate and group bookings from 2015, not typical guests.
6. **Season.** Arrivals between April and August are cancelled more often (up to 32%) than arrivals in autumn and winter (down to 21%).

## The model

The model predicts cancellation using only what the hotel knows on the day of booking: 27 inputs, including lead time, market segment, country, deposit type and special requests. The year was left out because the model will be used on future years it has never seen.

The data was split into 80% for training and 20% for testing. The test set was not used for any decision until the very end. Models were compared using 5-fold cross-validation on the training data.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Always predict "not cancelled" | 72.3% | – | 0% | – |
| Logistic regression | 79.6% | 67.5% | 50.5% | 57.8 |
| Random forest | 84.4% | 76.2% | 63.3% | 69.1 |
| Gradient boosting | 83.6% | 73.4% | 63.9% | 68.3 |

*These scores were measured before parking spaces were removed (see below).*

- **Precision**: when the model says a booking will be cancelled, how often it is right.
- **Recall**: out of all real cancellations, how many the model catches.

**Why gradient boosting.** The random forest and gradient boosting scored almost the same. The deciding factor was size: the trained random forest was 472 MB, too big for GitHub and impractical for a web app, while gradient boosting was 0.4 MB.

**Testing my own doubts.** During cleaning I wasn't sure about some columns, so I tested them:

- **Parking spaces.** Not one of the 7,289 bookings with a parking space was cancelled. That almost certainly means parking was recorded when the guest arrived, so the column gives away the answer. I removed it, even though it lowered the score.
- **Special requests.** These may sometimes be added after booking. But guests with requests still cancelled at 17–22%, so the requests were often recorded before the cancellation. I kept this column and noted it as a limitation.
- **The 432 cleared prices.** Clearing them or keeping them as 0 made no difference to the score.

**Choosing the cut-off.** The model gives each booking a probability. The idea is that the hotel sends a reminder to bookings flagged as risky. A reminder sent to a guest who was coming anyway costs almost nothing, so I set the cut-off at 40% instead of the usual 50%. At that point the model catches more cancellations, and precision and recall are about equal.

### Final result on the 17,326 test bookings

| | Predicted to arrive | Predicted to cancel |
|---|---|---|
| **Actually arrived** (12,530) | 10,905 | 1,625 |
| **Actually cancelled** (4,796) | 1,418 | 3,378 |

- Accuracy 82.4%, against 72.3% for always predicting "not cancelled"
- Precision 67.5%: two out of three flagged bookings were actually cancelled
- Recall 70.4%: the model caught 7 out of 10 cancellations
- These match the cross-validation scores almost exactly, so the model works as well on new bookings as on the ones it learned from.

### What the model relies on most

Shuffling one input at a time and measuring how much the score drops shows that the model depends most on the travel agent, the guest's country, lead time, market segment and special requests.

Deposit type ranks low, even though non-refundable bookings were almost always cancelled. Those bookings mostly come from the same agents and segments, so the model can recognise them from those columns instead.

## Limitations

- The data comes from two hotels in Portugal between 2015 and 2017. The model may not work as well for other hotels or later years without retraining.
- The dataset only stores the latest value of each column. Some details, such as special requests or the guest's country, may have been updated after the booking was made, so real-world results could be a little lower.
- The data was split at random. A stricter test would train on earlier bookings and test on later ones, which is how a hotel would actually use the model.
- The non-refundable and previous-cancellation patterns look partly like quirks of how these hotels recorded bookings, and not only like guest behaviour.

## Tools

Python, pandas, scikit-learn, matplotlib, Jupyter, Streamlit, Git and GitHub.
