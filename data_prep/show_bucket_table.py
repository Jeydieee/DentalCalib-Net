# prints how many images have 0, 1 or 2+ impacted teeth, overall and per split (read-only)
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import json
import pandas as pd

with open(project_path("data_prep", "label_output", "strat_labels.json")) as f:
    data = json.load(f)
label_of = dict(zip(data["image_ids"], data["labels"]))

columns = {"All": list(label_of.values())}
for split in ("train", "val", "test"):
    ids = pd.read_csv(project_path("data_prep", "split_output", f"{split}_ids.csv"))["image_id"]
    columns[split] = [label_of[i] for i in ids]

table = (
    pd.DataFrame({name: pd.Series(values).value_counts() for name, values in columns.items()})
    .reindex(["0", "1", "2+"])
    .fillna(0)
    .astype(int)
)
table.loc["Total"] = table.sum()
table.index = ["0 impacted", "1 impacted", "2+ impacted", "Total"]
print(table.to_string())