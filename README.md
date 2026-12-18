# Predicting NYC Airbnb Prices

**Data Bootcamp (ECON-UB 232), Fall 2026 – Final Project**
**By:** Dianna Mirtayeva

## Repository contents

| File | What it is |
|---|---|
| `01_eda.ipynb` | exploratory data analysis: cleaning, price distribution, borough/room type, location map, correlations |
| `02_modeling.ipynb` | the models: baseline, linear regression, decision tree, random forest, plus the comparison |
| `src/prep.py` | cleaning and feature code, used by both notebooks |
| `data/AB_NYC_2019.csv` | the dataset |
| `requirements.txt` | packages needed |

To run it: `pip install -r requirements.txt`, then open the notebooks in order. Run them from the repo folder so the `data/` and `src/` paths work.

---

## 1. Introduction

If you're a new Airbnb host in NYC, how much should you charge per night? And if you're a guest, is a listing overpriced? In this project I try to **predict a listing's nightly price** from information that's in the listing: neighborhood, room type, number of reviews, availability and minimum nights. Price is a number, so this is a **regression** problem.

I started with a simple linear regression and then tried a decision tree and a random forest to see if they predict better.

**Summary of findings**
- **Room type and location explain most of the price.** An entire home costs more than double a private room, and Manhattan is about 78% pricier than the Bronx once room type is held fixed.
- **The random forest did best.** On the test set it explains about **65%** of the variation in log(price) and is off by **about \$44** on a typical listing (MAE). The median-guess baseline is off by \$72, and the simple linear regression by \$51.
- A lot of the price is still unexplained, because the data doesn't include size, bedrooms, amenities or photos.

## 2. Data description

- **Source:** [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) on Kaggle, originally scraped by [Inside Airbnb](http://insideairbnb.com/) in 2019.
- **Unit of observation:** one row = one listing. 48,895 listings, 16 columns.
- **Target:** `price` (USD per night).
- **Features used:**
  - `neighbourhood_group` (borough)
  - `neighbourhood` (the 30 most common, the rest grouped as "Other")
  - `latitude`, `longitude`
  - `room_type`
  - `minimum_nights`
  - `number_of_reviews`, `reviews_per_month`
  - `availability_365`
  - `calculated_host_listings_count`
  - `days_since_review` (made from `last_review`)

**Cleaning** (see `src/prep.py`):
- dropped 11 listings priced at \$0 and 239 listings above \$1,000 a night (about 0.5% of rows). These are mostly luxury or fake listings that would distort the models
- dropped listings with a minimum stay over 365 nights
- set `reviews_per_month` to 0 for listings with no reviews (that's why it was missing)
- turned the `last_review` date into days since the last review

This leaves **48,631 listings**.

**What the EDA showed:**
- Price is very right-skewed (median \$106, max \$10,000), so I model **log(price)** and convert predictions back to dollars.
- Median prices: entire home \$160, private room \$70, shared room \$45.
- Manhattan and Brooklyn are about 85% of the listings.
- On a map, prices are highest in lower and midtown Manhattan and drop as you move away.
- Each numeric feature on its own is only weakly correlated with log(price); all correlations are under 0.15.

## 3. Models and methods

- **Train/test split:** 80/20 (38,904 train, 9,727 test) with a fixed random seed. The test set was only used for the final comparison.
- **Target:** log(price). Errors are reported in dollars after converting back.
- **Preprocessing:** one-hot encoding for borough, room type and neighbourhood, inside a scikit-learn `Pipeline` with `ColumnTransformer`.
- **Models:**
  1. **Baseline:** predict the median log price for every listing.
  2. **Linear regression (simple):** borough, room type, number of reviews, availability, minimum nights (the original proposal features).
  3. **Linear regression (all features):** adds neighbourhood, lat/long, reviews per month, host listing count and days since review.
  4. **Decision tree:** `max_depth` picked using a separate validation split taken from the training data. I tried depths 1–20 and depth 8 had the lowest validation error.
  5. **Random forest:** 200 trees, `min_samples_leaf=5`, `max_features=0.5`.
- **Metrics:** RMSE and MAE in dollars, and R² on log(price).

## 4. Results and interpretation

| Model | RMSE (\$) | MAE (\$) | R² (log price) |
|---|---|---|---|
| Baseline (median) | 118.0 | 71.5 | 0.00 |
| Linear regression (simple) | 93.8 | 51.2 | 0.52 |
| Linear regression (all features) | 90.4 | 48.8 | 0.57 |
| Decision tree (depth 8) | 87.8 | 46.9 | 0.60 |
| **Random forest** | **82.5** | **43.6** | **0.65** |

**Linear regression coefficients (simple model).** Because the target is log(price), the coefficients can be read as % changes, holding the other features fixed:
- private room: about **54% cheaper** than an entire home
- shared room: about **69% cheaper** than an entire home
- compared to the Bronx: Manhattan **+78%**, Brooklyn **+30%**, Queens **+14%**, Staten Island about the same
- each extra day of availability per year: about +0.07%, so a listing open all year is roughly 26% pricier than one that's never open
- each extra minimum night: about −0.3%
- more reviews: very slightly cheaper, probably because cheaper places get booked more often

**Decision tree.** Training error keeps falling as the tree gets deeper, but validation error bottoms out at depth 8 and then rises. That's overfitting, and it's why the depth had to be tuned.

**Random forest.** It's the best on every metric. It improves on the simple linear model by about \$7–8 in MAE, mostly because it can use exact location (lat/long) and combinations like "entire home in Manhattan." Its top features are:
1. room type (entire home / private room)
2. longitude and latitude
3. availability
4. being in Manhattan

**Where it struggles.**
- It pulls predictions toward the middle, so expensive listings get under-predicted and the cheapest ones over-predicted.
- Typical errors are about \$37 for entire homes and about \$14 for private rooms.
- An R² of 0.65 is decent, but about a third of the variation is still unexplained.

## 5. Conclusion and next steps

Room type and location drive most of an NYC Airbnb's price. More flexible models help: going from linear regression to a random forest cut the typical error from about \$51 to about \$44. The ranking of models matched what I expected, though the gain from the forest was smaller than I thought it would be. The data is probably missing the most important information, not the model.

**Next steps**
- **More features.** The newer [Inside Airbnb](http://insideairbnb.com/get-the-data/) files have bedrooms, bathrooms, accommodates, amenities and review scores, which should help a lot.
- **Text.** Listing names like "Luxury 3BR loft" carry information. A next step is to turn names into embeddings with a pre-trained Hugging Face sentence-transformer and add them as features.
- **Better models and tuning.** Try gradient boosting (e.g. `HistGradientBoostingRegressor`) and cross-validated hyperparameter search for the forest.
- **Time.** The data is one snapshot from 2019, before COVID. Prices and the number of listings have changed a lot since, so the model should be retrained on current data before anyone uses it.
- **Limitations:**
  - Listed price isn't the price guests actually pay; there are discounts, cleaning fees and seasonal changes.
  - Dropping listings above \$1,000 means the model shouldn't be used for luxury listings.
