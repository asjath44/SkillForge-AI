"""Download IBM HR Attrition (fictional) from IBM's GitHub repo. ODbL/DbCL - see data/README.md."""
import pathlib, urllib.request, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from skillforge.data import DATA_URL, ROOT
out = ROOT / "storage" / "ibm_hr_attrition.csv"; out.parent.mkdir(exist_ok=True)
urllib.request.urlretrieve(DATA_URL, out); print(f"saved {out} ({out.stat().st_size} bytes)")
