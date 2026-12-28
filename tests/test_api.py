from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)
ok = {"TEMP": 5, "PRES": 1020, "DEWP": -8, "RAIN": 0, "WSPM": 1.5,
      "wd": "NE", "hour": 9, "month": 1, "station": "Dongsi"}

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_predict():
    r = client.post("/predict", json=ok)
    assert r.status_code == 200 and r.json()["pm25"] >= 0

def test_entree_invalide():
    assert client.post("/predict", json=dict(ok, hour=30)).status_code == 422