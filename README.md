# How much does an NYC Airbnb cost per night? Predicting listing prices

**Dianna Mirtayeva** · Data Bootcamp · Final Project · Fall 2026

![every listing colored by price](figures/04_price_map.png)

## Repo layout

```
nyc-airbnb-price/
├── README.md                 <- the write up (you're reading it)
├── data/AB_NYC_2019.csv      <- raw data (Kaggle / Inside Airbnb)
├── src/
│   ├── data_prep.py          <- loading, cleaning, feature engineering
│   ├── modeling.py           <- feature matrix, train/test split, metrics
│   └── plot_style.py         <- my chart colors (NYC subway line colors)
├── notebooks/
│   ├── 01_eda.ipynb          <- exploratory data analysis
│   └── 02_modeling.ipynb     <- baseline, linear regression, decision tree, random forest
├── figures/                  <- every chart, saved from the notebooks
└── requirements.txt
```

The code is kept separate from the analysis: the `src/` files do the actual work and both notebooks import from them, so the EDA and the models are always using the exact same cleaned data. To rerun everything: `pip install -r requirements.txt`, then open the notebooks from inside `notebooks/` and run them in order (02 takes ~3 min, mostly the random forest).

---

## 1. Introduction

If you're a host putting your apartment on Airbnb, the first hard question is what to charge. Too high and nobody books, too low and you lose money. As a guest you also want to know if a listing is a good deal or overpriced for where it is.

So the question for this project is: **can we predict a listing's nightly price from things like its neighbourhood, room type, number of reviews, availability and minimum nights?** Price is a continuous number, so this is a regression problem. I compared four models: a baseline that always guesses the median, linear regression, a decision tree, and a random forest.

**Summary of findings**
- The **random forest** is the best model. On listings it never saw, it's off by **$43 on average** (median miss $22) and explains **66% of the variance in log price**. The baseline is off by $71, linear regression by $47
- **Room type matters most.** Holding location fixed, a private room is about 52% cheaper than an entire apartment and a shared room about 67% cheaper
- **Location is second**: Manhattan listings are ~35% more expensive than the Bronx even after controlling for everything else, and price drops ~2% for every km away from Times Square
- Reviews, availability and minimum nights have weak, non-linear effects. Linear regression basically ignores them, the random forest actually uses them
- The models' weak spot is **expensive listings** (over $400), which they underpredict by a lot, because the data has nothing about bedrooms, size or amenities

## 2. Data description

**Source:** "New York City Airbnb Open Data" on Kaggle (uploaded by dgomonov), which comes from [Inside Airbnb](http://insideairbnb.com/), a project that scrapes public Airbnb listings. It's a snapshot of NYC listings in 2019 (the latest review date in the file is July 8, 2019).

**Size:** 48,895 listings, 16 columns.

| column | what it is |
|---|---|
| `price` | **target**, price per night in $ |
| `neighbourhood_group` | borough (Manhattan, Brooklyn, Queens, Bronx, Staten Island) |
| `neighbourhood` | 221 neighbourhoods |
| `latitude`, `longitude` | location |
| `room_type` | Entire home/apt, Private room, Shared room |
| `minimum_nights` | minimum stay |
| `number_of_reviews`, `reviews_per_month`, `last_review` | review activity |
| `calculated_host_listings_count` | how many listings the host has |
| `availability_365` | days per year the listing is bookable |
| `name`, `host_name`, `id`, `host_id` | text / ids |

**Cleaning** (all in `src/data_prep.py`):
- Price was very skewed: median $106, but 11 listings at $0 and a max of $10,000. I kept listings between **$10 and $1,000**, which drops 250 rows (0.5%)
- `reviews_per_month` was missing for the 10,052 listings with zero reviews, so I filled it with 0
- capped `minimum_nights` at 365 (some were 1,250)
- I model **log(price)** instead of price. The log version is close to a normal distribution, and it makes coefficients read as % changes, which makes more sense for prices

**Features I made:**
- `dist_times_sq_km`: distance to Times Square using the haversine formula on lat/long
- `days_since_review` and `has_reviews`: is the listing still active?
- `is_blocked`: availability = 0 (36% of listings, probably inactive calendars)
- `multi_host`: host has more than one listing
- title keywords: whether the name contains "luxury", "cozy", "studio", "loft", "view", plus title length
- neighbourhoods with fewer than 100 listings (156 of the 221) grouped into "Other"

**Main things from the EDA** (`notebooks/01_eda.ipynb`):

| | |
|---|---|
| ![](figures/03_price_by_borough.png) | ![](figures/06_room_type.png) |

- Median price: Manhattan $149, Brooklyn $90, Queens $75, Staten Island $75, Bronx $65
- Entire home median $160 vs private room $70 vs shared $45
- 61% of Manhattan listings are entire apartments vs ~35% in the Bronx, so part of the "Manhattan is expensive" effect is really a room type effect. But Manhattan is still the priciest inside every room type
- Distance to Times Square has a -0.40 correlation with log price. Nothing else numeric is above 0.15
- Most expensive neighbourhoods (100+ listings): Tribeca ($282), Midtown, Financial District, West Village. Cheapest: Borough Park, Elmhurst, East Elmhurst, Ridgewood, Woodside (~$54-60)
- Reviews/availability/min nights relationships are weak and not straight lines (for example 1-night listings have a median of $90, 30+ night ones $130)

## 3. Models and methods

**Setup**
- 89 features after one-hot encoding (borough, room type, neighbourhood)
- target = log(price)
- 80/20 train/test split with a fixed random seed (38,916 train / 9,729 test). The test set is only used for the final evaluation of each model
- hyperparameters picked with cross validation **on the training set only**
- metrics reported in dollars (MAE, median absolute error, RMSE) after converting predictions back with exp(), plus R² on both the log and dollar scale

**Models**
1. **Baseline**: always predicts the training median. Anything useful has to beat this
2. **Linear regression** (scikit-learn `LinearRegression`): checked with 5-fold CV. Easy to interpret since each coefficient is a % change in price
3. **Decision tree** (`DecisionTreeRegressor`): grid search over `max_depth` (2 to unlimited) and `min_samples_leaf` (1, 10, 30, 60), 5-fold CV, 36 combinations. Best: depth 10, leaf size 60
4. **Random forest** (`RandomForestRegressor`): grid search over `max_features` (0.33, 0.6) and `min_samples_leaf` (3, 8) with 100 trees and 3-fold CV (fewer folds because each fit is slow). Best: max_features 0.33, leaf size 3. Final model refit with 200 trees

For interpretation I used the linear regression coefficients and **permutation importance** for the random forest (shuffle one column, see how much worse the test error gets), since the built-in tree importance is known to favor continuous columns.

## 4. Results and interpretation

![model comparison](figures/13_model_comparison.png)

| model | MAE | median abs error | RMSE | R² (log price) | R² ($) |
|---|---|---|---|---|---|
| Baseline (median) | $71.4 | $45.0 | $118.3 | -0.01 | -0.09 |
| Linear Regression | $46.9 | $25.0 | $88.2 | 0.59 | 0.39 |
| Decision Tree | $46.1 | $23.8 | $86.8 | 0.61 | 0.41 |
| **Random Forest** | **$42.5** | **$22.3** | **$81.2** | **0.66** | **0.49** |

**Linear regression** gets most of the way there. It cuts the baseline error by about a third, and the CV error (0.427 on the log scale) matched the test error, so no overfitting. Its coefficients are the easiest way to explain what drives price:

![coefficients](figures/10_lr_coefficients.png)

Private room -52%, shared room -67%, Manhattan +35%, "luxury" in the title +21%, "cozy" -11%, about -2% per km from Times Square. One thing I didn't expect: "studio" looked expensive in the EDA (studios are entire apartments), but once room type is controlled for, studios are 23% *cheaper* than other entire apartments, which makes sense because they're smaller.

**The decision tree** barely beat linear regression ($46 vs $47). The depth curve shows how fast a tree overfits: unlimited depth gets almost zero training error but much worse CV error. The first splits of a small tree are private room → shared room → distance to Times Square → Midtown, so it found the same two big drivers as the EDA on its own.

![tree](figures/12_small_tree.png)

**The random forest** was best on every metric. The out-of-bag R² (0.657) is basically the same as the test R² (0.658), so the result looks reliable and not lucky. Averaging many trees trained on different rows and columns removes the blockiness of a single tree. Permutation importance:

![importance](figures/15_rf_importance.png)

Room type is still #1 by far, then location (distance, longitude). But **availability_365 and minimum_nights** come next, two features linear regression gave almost no weight. So the non-linear patterns from the EDA were real, and that's a big part of why the forest wins.

**Where it fails.** The typical listing is off by about 22%, and that's pretty even across boroughs (21-24%) and room types. But the model squeezes everything toward the middle: it overpredicts cheap listings a little and **badly underpredicts expensive ones** (median miss of about -$293 for listings over $400). This isn't really fixable with these columns. What makes a place cost $600 is bedrooms, size, design, amenities, and none of that is in this dataset.

![errors](figures/16_errors.png)

**How useful is this in practice?** Being off by ~$43 (or ~22%) on a typical $100-150 listing is good enough to tell a new host a reasonable price range for their area and room type, or to flag a listing as clearly over/under priced. It's not good enough to set an exact price, especially for high-end places.

## 5. Conclusion and next steps

**Summary.** I predicted nightly NYC Airbnb prices with three models. The random forest did best (MAE $43, R² 0.66 on log price), followed by the decision tree and linear regression, which were close to each other (~$46-47). Room type and location explain most of the price, and the forest gets its extra edge from non-linear effects of availability and minimum nights. Linear regression is still useful as the "explainable" model.

**Limitations**
- The data is from **2019**, before COVID and before NYC's 2023 short-term rental law (Local Law 18), which removed most short stays. Prices and the market look really different now, so this model shouldn't be used for current prices without retraining
- Listed price ≠ price people actually pay (no info on discounts, cleaning fees or occupancy)
- No info about the apartment itself (bedrooms, bathrooms, size, amenities, photos)
- I dropped prices over $1,000, so the model doesn't apply to the very top of the market

**Next steps**
1. **Use the full Inside Airbnb file** (`listings.csv.gz` has 70+ columns): bedrooms, bathrooms, accommodates, amenities, review scores, superhost status. I expect this would help the expensive listings the most
2. **Gradient boosting** (XGBoost / LightGBM) usually beats random forest on tabular data like this, plus a bigger hyperparameter search
3. **Better location features**: distance to the nearest subway station (MTA station data is public), number of nearby restaurants/attractions, instead of just Times Square
4. **Text features from titles/descriptions** with TF-IDF, since even 5 hand picked words already helped
5. **Retrain on recent data** and compare 2019 vs now to see how the 2023 law changed prices
6. Predict a **price range** (quantile regression) instead of one number, which is more honest given the 22% typical error and more useful for a host

---

*Data: Kaggle "New York City Airbnb Open Data" (dgomonov), originally from Inside Airbnb. Tools: pandas, numpy, matplotlib, seaborn, scikit-learn.*
