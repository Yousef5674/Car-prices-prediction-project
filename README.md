# Car Price Predictor

A Streamlit regression app that estimates a car's price from its specifications. Includes the dataset, a reproducible training script, a saved scikit-learn pipeline, and the original exploratory notebook.

## Features
- Brand-dependent car model selector
- Year, engine size, mileage, fuel type, transmission and condition inputs
- One-hot encoding and numeric scaling inside a saved pipeline
- Ridge and Random Forest compared using 5-fold cross-validation on the training split
- Held-out test metrics displayed in the app

## Run locally
Use Python 3.11 or 3.12. From the project root:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The saved model is included. To retrain it (e.g. after changing the data), run `python train.py` before starting the app. Only load trusted joblib files. If loading fails due to version incompatibility, retrain in your environment.

## Data and methodology
`data/car_prices.csv` contains 2,500 rows. `Price` is the target; `Car ID` is excluded. The eight input columns are Brand, Model, Year, Engine Size, Mileage, Fuel Type, Transmission and Condition. Currency and mileage units are not documented in the supplied data.

An 80/20 split with random seed 42 is used. Model selection uses mean absolute error in five-fold cross-validation on the training set only. The selected pipeline is evaluated on the held-out test set. See `artifacts/metrics.json` for results.

**Limitations:** The included model has weak predictive performance on the test set (R² approximately -0.019). It is a demonstration, not a reliable valuation tool. Estimates are in the dataset's original price units. The dataset's provenance and license were not provided; confirm permission before publishing it or the notebook. The original notebook is retained for reference and may use a different workflow and filenames than `train.py`.

## Structure
```
app.py                     Streamlit interface
train.py                   Training and evaluation
requirements.txt           Dependencies
data/car_prices.csv        Input dataset
artifacts/model.joblib      Trained pipeline and input metadata
artifacts/metrics.json      Evaluation results
notebooks/                 Original regression notebook
.streamlit/config.toml     App theme
```

## Deploy on Streamlit Community Cloud
Push the repository to GitHub, create an app in Streamlit Community Cloud, select the repository and branch, and set the entrypoint to `app.py`. Use Python 3.11 or 3.12. No secrets are required.

## Publish to GitHub
Create an empty GitHub repository, then from this folder:

```bash
git init
git add .
git commit -m "Add car price prediction Streamlit project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
