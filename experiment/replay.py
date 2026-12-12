"""Build an offline Chinese paired replay page next to the raw videos."""
import json
from pathlib import Path
import argparse


def build(folder):
    rows = []
    for file in sorted(folder.glob("P[0-9][0-9].json")):
        d = json.loads(file.read_text(encoding="utf-8"))
        item = d["result"]
        item["ee"] = [[round(p*1000) for p in t["ee"]] for t in d["trace"]]
        item["parts"] = list(dict.fromkeys(c[1] for c in d["contacts"]))
        assert (folder/item["video_path"]).is_file()
        rows.append(item)
    assert rows and len(rows) % 12 == 0
    template=Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    payload=json.dumps(rows,separators=(",",":")).replace("<","\\u003c")
    (folder/"index.html").write_text(template.replace("/*EPISODES*/[]",payload),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path,nargs="?",default=Path("runs/pilot"))
    build(p.parse_args().directory)
