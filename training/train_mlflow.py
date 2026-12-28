import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Données et découpage par date
df = pd.read_csv("data/air_quality_clean.csv", parse_dates=["date"])
X = pd.get_dummies(df.drop(columns=["date", "PM2.5"]), columns=["wd", "station"])
y = df["PM2.5"]
train = df["date"] <= df["date"].quantile(0.8)
X_train, X_test = X[train], X[~train]
y_train, y_test = y[train], y[~train]

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("air-quality")

modeles = {
    "regression-lineaire": LinearRegression(),
    "random-forest": RandomForestRegressor(
        n_estimators=50, max_depth=8, min_samples_leaf=50,
        n_jobs=-1, random_state=42),
}

# Entraînement, évaluation et suivi
for nom, modele in modeles.items():
    with mlflow.start_run(run_name=nom):
        modele.fit(X_train, y_train)
        scores = {}
        for part, Xp, yp in [("train", X_train, y_train), ("test", X_test, y_test)]:
            pred = modele.predict(Xp)
            scores[f"mae_{part}"] = mean_absolute_error(yp, pred)
            scores[f"rmse_{part}"] = mean_squared_error(yp, pred) ** 0.5
            scores[f"r2_{part}"] = r2_score(yp, pred)
        mlflow.log_params(modele.get_params())
        mlflow.log_metrics(scores)
        mlflow.sklearn.log_model(
            modele, name="model", serialization_format="cloudpickle")
        print(nom, {k: round(v, 3) for k, v in scores.items()})