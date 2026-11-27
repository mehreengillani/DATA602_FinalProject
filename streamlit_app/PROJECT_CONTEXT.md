# Project context: Airbnb price analysis (DATA 602)

**Author:** Mehreen Ali Gillani · **Course:** DATA 602 final project (first semester), supervised by Prof. Nicholas Schettini
**Repo:** https://github.com/mehreengillani/DATA602_FinalProject
**Data:** Kaggle, *airbnb-site-hotel* (willianoliveiragibin): 86,186 listings × 23 columns, 11 cities in North America, Europe and Asia.

## Research question
What are the key determinants of Airbnb listing prices, and can a model built on property, location and host
features help hosts price a listing?

## Dataset at a glance
| Column (raw) | Meaning / notes |
|---|---|
| `price` | nightly price (USD-scale). Stored as text; **many values use decimal commas** (`22,857`) |
| `city`, `area` | 11 cities; area = North America / Europe / Asia |
| `room_type` | coded 1–4 → Shared room, Private room, Entire home/apt, Hotel room (decoded from listing names and prices) |
| `accommodates`, `bedrooms`, `beds`, `bathrooms` | size. `bathrooms` is text with decimal commas and is 0 for every listing in Munich, Singapore, Taipei (= not recorded) |
| `reply time` | 1 = replies within a day (22% missing) |
| `guest favourite` | badge, 0/1 |
| `host since` | host tenure in days |
| `host total listings count`, `total reviewers number` | host size, review count |
| `host response rate`, `host acceptance rate` | fractions with decimal commas (`0,9` = 90%) |
| `consumer` | a 0–7 rating that exists only for North American listings (59% missing) |
| `host Certification` | 1 or missing |
| `sales`, `listing number`, `id`, `name`, `host_name` | not used |

## Version 1 (semester submission)
* **Notebooks:** `AirBnB_DataCleaning.ipynb` (cleaning + EDA), `LR_AirBnB.ipynb` (models). Extra experiments in the
  local folder: `AirBnB_EDA.ipynb`, `AirBnB_price_prediction.ipynb`, `LR_AirBnB-logPrice.ipynb`, `LR_AirBnB-price_nocap.ipynb`.
* **Cleaning:** dropped `consumer`, imputed `reply time` with the median, imputed price with group medians
  (city × room × accommodates), removed 5,144 duplicates, capped price/bathrooms/bedrooms/accommodates at the 99th–99.5th percentile.
* **Features:** `is_spacious` (2+ bed & 2+ bath), `beds_per_guest`, `host_reliability` (response × acceptance).
* **Results (random 80/20 split, $ target capped at $1,296):** HistGB R² 0.630, Random forest 0.614, Gradient boosting 0.567,
  KNN 0.495, Linear 0.475, SVM 0.373.
* **Reported takeaways:** size and location drive price; Singapore premium, Berlin/Hong Kong/Tokyo discounts;
  host response metrics have little effect; tree models beat linear models.

## Issues found on review
1. **Price parsing bug.** `pd.to_numeric(price, errors='coerce')` turned decimal-comma prices into NaN: price looked
   29.6% missing instead of 6.3%. Tokyo 99%, Taipei 95%, Hong Kong 87% of prices were thrown away and replaced by
   group medians, distorting the Asian-city results.
2. **Imputed target.** Those imputed medians were then used as the prediction target, which is easy to predict and
   inflates R².
3. **Rates divided by 100 twice:** `0,9` became 0.009.
4. **`room_type` used as a number** (hotel = 4 > entire home = 3) in linear models.
5. **`bathrooms = 0`** in three cities is "not recorded", not zero bathrooms.
6. **Random split with multi-listing hosts:** the same host's near-identical listings appear in train and test.
7. KNN/SVM were trained on unscaled features (SVM on a 5k sample with a linear kernel), so their comparison wasn't fair.

## Version 2 (this folder)
* `src/cleaning.py` fixes 1, 3, 4, 5, drops rows with no price, removes 403 exact duplicates and prices outside $10–$5,000,
  keeps host tenure. Result: **80,271 listings**.
* `src/train.py`: log-price target, **5-fold GroupKFold on host_id**, models = city×room baseline, ridge, random forest,
  HistGB; permutation importance; 10th/90th-percentile HistGB models with conformal calibration for price ranges.

| Model (unseen hosts) | R² log price | MAE | Median % error |
|---|---|---|---|
| Baseline: city × room median | 0.409 | $105 | 39% |
| Ridge regression | 0.557 | $92 | 34% |
| Random forest | 0.623 | $83 | 29% |
| **Hist gradient boosting** | **0.627** | **$83** | **30%** |

**Reconciling with v1's 0.630** (same capped-$ setup, default HistGB): correct parsing + no imputed targets → 0.594;
splitting by host → 0.526. On the log setup a random split scores 0.716 vs 0.627 grouped, so ~0.09 of R² comes from host leakage.

**Price ranges:** raw 10–90% quantile models cover only 69% of unseen hosts' prices; after conformal calibration 80%.

## Key findings (v2)
1. **City, guest capacity and room type** carry ~81% of permutation importance (city 0.30, guests 0.24, room type 0.17).
2. **Location multiplier:** median 2-guest entire place: Singapore $238, Amsterdam $202, Sydney $200, New York $166 …
   Hong Kong $94, Tokyo $93, Berlin $90, Taipei $76. For the same spec the model puts Singapore ≈3× Hong Kong.
3. **Host features together ≈9% of importance.** Guest favourites are ~20% pricier in raw within-city/room comparisons,
   but the badge adds little once size and location are known.
4. **Tree models beat linear** because effects are multiplicative and interact with city and room type.
5. **Evaluation choices moved the headline number more than algorithm choice did.**

## Limitations / future work
No coordinates/neighbourhood, listing text, photos, amenities or dates (seasonality). Ratings exist only for North America.
Next steps: geospatial features, NLP on listing names, calendar data, SHAP explanations.

## Streamlit app
`streamlit run app.py` → pages: Overview · Data cleaning · Market explorer · Price drivers · Model comparison · Price estimator.
