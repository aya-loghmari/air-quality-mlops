import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/air-quality-model@champion")
print("Champion charge :", type(model).__name__)
print("Variables :", list(model.feature_names_in_))