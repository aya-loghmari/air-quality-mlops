import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = mlflow.MlflowClient()
nom = "air-quality-model"

actuel = client.get_model_version_by_alias(nom, "champion").version
autre = "1" if str(actuel) != "1" else "2"

client.set_registered_model_alias(nom, "champion", autre)
print("champion -> version", autre)
client.set_registered_model_alias(nom, "champion", actuel)
print("retour : champion -> version", actuel)