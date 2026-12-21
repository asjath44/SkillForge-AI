import pathlib, sys, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"src"))
from skillforge.cli import DEMO
from skillforge.predict import predict_one
print(json.dumps(predict_one(DEMO), indent=2))
