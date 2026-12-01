# Used Car Price Predictor

A Flask web app that estimates the resale price (in ₹) of a used car from its company, model, year of purchase, fuel type, and kilometres driven. A Linear Regression pipeline trained on scraped Quikr listings powers the predictions.

![Demo](demo.png)

![Prediction](predict.png)

## Features

- Cascading form: choose company, model, year, fuel type, and kilometres driven
- Real-time price prediction from a pre-trained scikit-learn pipeline
- End-to-end workflow: raw data, cleaning, EDA, model training, deployment
- Ready for deployment with `gunicorn` (`Procfile` included)

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| ML | scikit-learn (Linear Regression, OneHotEncoder, ColumnTransformer, Pipeline) |
| Data | Pandas, NumPy |
| Web | Flask, Flask-CORS, HTML/CSS (Bootstrap) |
| Deployment | Gunicorn, Heroku-style `Procfile` |

## Dataset

- Source: listings scraped from Quikr (`quikr_car.csv`, 891 rows)
- After cleaning: `Cleaned_Car_data.csv` (816 rows)
- Features: `name`, `company`, `year`, `kms_driven`, `fuel_type`
- Target: `Price` (₹)

Cleaning steps (see `Quikr_Analysis.ipynb`): removed non-numeric years, "Ask For Price" entries, and malformed kilometre values; standardised car names; dropped outliers.

## Model

- Preprocessing: `OneHotEncoder` on `name`, `company`, `fuel_type`; numeric columns passed through
- Model: `LinearRegression` in a scikit-learn `Pipeline`
- Saved as `LinearRegressionModel.pkl`

> **Note on the reported score:** the notebook reports R² ≈ 0.92, obtained by searching over 1,000 random train/test splits and keeping the best one. This overstates real-world performance. A fairer estimate would use cross-validation (see "Future Improvements").

## Project Structure

```
.
├── application.py            # Flask app (routes: / and /predict)
├── templates/index.html      # Frontend form
├── LinearRegressionModel.pkl # Trained pipeline
├── Cleaned_Car_data.csv      # Cleaned dataset
├── quikr_car.csv             # Raw scraped dataset
├── Quikr_Analysis.ipynb      # Cleaning, EDA, training
├── requirements.txt
├── Procfile
├── demo.png
└── predict.png
```

## Getting Started

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python application.py
```

Open http://127.0.0.1:5000

> The pickled model was created with scikit-learn 0.22.2. Loading it with a much newer version may fail. Either use the pinned versions in `requirements.txt` on an older Python (3.7/3.8), or re-run the notebook to regenerate `LinearRegressionModel.pkl`.

## Future Improvements

- Replace the best-seed split with k-fold cross-validation and report MAE/RMSE alongside R²
- Try Random Forest / Gradient Boosting and compare
- Add input validation and error handling in `/predict`
- Retrain on a larger, more recent dataset
- Pin modern dependency versions and add a Dockerfile

## Credits

This project is based on [rajtilakls2510/car_price_predictor](https://github.com/rajtilakls2510/car_price_predictor). Original data, notebook, and app structure are by the original author.

### My contributions

<!-- Edit this list to match what you actually did. Examples: -->
- Re-ran and documented the analysis notebook
- Rewrote the README and documented setup
- (Add: anything you changed, fixed, or extended)

## License

Add a license that is compatible with the original repository's license. Check the original repo before choosing one.
