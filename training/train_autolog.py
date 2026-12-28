import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

df = pd.read_csv("data/air_quality_clean.csv", parse_dates=["date"])
X = pd.get_dummies(df.drop(columns=["date", "PM2.5"]), columns=["wd", "station"])
y = df["PM2.5"]
train = df["date"] <= df["date"].quantile(0.8)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("air-quality")
mlflow.sklearn.autolog(serialization_format="cloudpickle")

with mlflow.start_run(run_name="random-forest-autolog"):
    model = RandomForestRegressor(n_estimators=50, max_depth=8,
                                  min_samples_leaf=50, n_jobs=-1, random_state=42)
    model.fit(X[train], y[train])
    r2 = r2_score(y[~train], model.predict(X[~train]))
    mlflow.log_metric("r2_test", r2)
    print("R2 test :", round(r2, 3))