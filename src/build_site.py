"""Build the single-file offline website from the current competition checkpoint."""
import base64
import json
from pathlib import Path
import joblib
import pandas as pd
from src.core import ROOT, DATA, F, CATEGORIES, GROUPS, schema
from src.model import A, S, P

def main():
    site = ROOT / "website"
    model = joblib.load(ROOT / "artifacts/model.joblib")
    ridge = model.base
    impute, scale = ridge.prep.steps[0][1], ridge.prep.steps[1][1]
    profiles = pd.read_csv(DATA / "Occupation ID Mapping.csv").merge(
        pd.read_csv(DATA / "train.csv"), on="id", validate="one_to_one"
    ).sort_values("профессия")
    payload = dict(fields=schema(), groups=GROUPS, categories=CATEGORIES,
                   profiles=json.loads(profiles[["профессия", *F]].to_json(orient="values",double_precision=15)),
                   threshold=json.loads((ROOT/"artifacts/model_config.json").read_text())["threshold"])
    arrays = dict(z=ridge.z, cat=ridge.cat, dual=ridge.dual, beta=model.beta,
                  median=impute.statistics_, mean=scale.mean_, scale=scale.scale_, A=A,S=S,P=P)
    payload.update({k:v.tolist() for k,v in arrays.items()})
    page = (site/"page.html").read_text(encoding="utf-8-sig")
    plot = base64.b64encode((ROOT/"reports/figures/occupation_map.png").read_bytes()).decode()
    page = page.replace("__PLOT__",plot).replace("__SCRIPT__", (site/"site.js").read_text(encoding="utf-8-sig"))
    page = page.replace("__DATA__",json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c"))
    (ROOT/"index.html").write_text(page, encoding="utf-8")

if __name__ == "__main__":
    main()
