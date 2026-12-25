from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
NUM = ['Year', 'Engine Size', 'Mileage']
CAT = ['Brand', 'Model', 'Fuel Type', 'Transmission', 'Condition']
FEATURES = NUM + CAT

def main():
    df = pd.read_csv(ROOT / 'data/car_prices.csv')
    X = df[FEATURES].copy()
    y = df['Price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    prep = ColumnTransformer([
        ('num', StandardScaler(), NUM),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT)
    ])
    candidates = {'Ridge': Ridge(alpha=1.0), 'Random Forest': RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42, n_jobs=-1)}
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([('preprocess', prep), ('regressor', estimator)])
        scores[name] = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring='neg_mean_absolute_error').mean())
    name = max(scores, key=scores.get)
    pipe = Pipeline([('preprocess', prep), ('regressor', candidates[name])])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    metrics = {'model': name, 'MAE': float(mean_absolute_error(y_test, pred)), 'MSE': float(mean_squared_error(y_test, pred)), 'RMSE': float(mean_squared_error(y_test, pred)**0.5), 'R2': float(r2_score(y_test, pred)), 'cv_mae': {k: -v for k,v in scores.items()}}
    options = {c: sorted(X_train[c].unique().tolist()) for c in CAT}
    pairs = {b: sorted(X_train.loc[X_train.Brand == b, 'Model'].unique().tolist()) for b in options['Brand']}
    ranges = {c: {'min': float(X_train[c].min()), 'max': float(X_train[c].max()), 'median': float(X_train[c].median())} for c in NUM}
    out = ROOT / 'artifacts'; out.mkdir(exist_ok=True)
    joblib.dump({'pipeline': pipe, 'features': FEATURES, 'options': options, 'pairs': pairs, 'ranges': ranges, 'metrics': metrics}, out / 'model.joblib')
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
