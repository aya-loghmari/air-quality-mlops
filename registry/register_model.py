import shutil
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["air-quality"],
    filter_string="tags.mlflow.runName = 'random-forest'",
    order_by=["start_time DESC"])
v = mlflow.register_model(f"runs:/{runs.iloc[0]['run_id']}/model", "air-quality-model")
mlflow.MlflowClient().set_registered_model_alias("air-quality-model", "champion", v.version)

model = mlflow.sklearn.load_model("models:/air-quality-model@champion")
shutil.rmtree("api/model", ignore_errors=True)
mlflow.sklearn.save_model(model, "api/model", serialization_format="cloudpickle")