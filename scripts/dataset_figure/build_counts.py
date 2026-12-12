"""Write counts.json for the dataset figure from the released dataset (cs282-data/, see configs/hf_data.yaml).

For each fact in facts.json: its metadata, the number of false and true documents, and every document-type label
with its false and true document counts. aggregate.py then groups the labels into format families.

    python scripts/dataset_figure/build_counts.py [--data cs282-data/data]
"""
import argparse
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ["case_id", "subject", "kind", "target_true", "target_new", "relation_id"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=HERE.parents[1] / "cs282-data" / "data")
    args = p.parse_args()
    out = []
    for fact in json.loads((args.data / "facts.json").read_text()):
        counts = {}
        for pol in ("false", "true"):
            with (args.data / "docs" / str(fact["case_id"]) / f"{pol}.jsonl").open() as f:
                counts[pol] = collections.Counter(json.loads(line)["doc_type"] for line in f)
        labels = sorted(set(counts["false"]) | set(counts["true"]))
        out.append({**{k: fact[k] for k in KEYS},
                    "counts": {pol: sum(c.values()) for pol, c in counts.items()},
                    "formats": [[label, counts["false"][label], counts["true"][label]] for label in labels]})
    (HERE / "counts.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {HERE / 'counts.json'} ({len(out)} facts)")


if __name__ == "__main__":
    main()
