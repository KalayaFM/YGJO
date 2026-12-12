"""Post-hoc sensitivity audit for the whole third layout, without pooling repeats."""
import argparse
import hashlib
import json
from pathlib import Path
from analyze import FIELDS, SHORT, dump_csv


def compare(folder, out):
    changes=[]
    for i in range(25,37):
        run=f"P{i:02d}"
        before=(folder/"first-pass"/(run+".json")).read_bytes()
        a=json.loads(before)
        b=json.loads((folder/"pilot"/(run+".json")).read_bytes())
        ra,rb=a["result"],b["result"]
        for k in ("init_slot","obstacle","target","method","noise_seed","state_snapshot_id"):
            assert ra[k]==rb[k]
        assert ra["init_slot"]=="3" and a["initial_state"]==b["initial_state"]
        assert all(x["noise"]==y["noise"] for x,y in zip(a["inference"],b["inference"]))
        diff=next((x["step"] for x,y in zip(a["trace"],b["trace"]) if x["act"]!=y["act"]),None)
        row=dict(run_id=run,method=ra["method"],obstacle=ra["obstacle"],target=ra["target"],
                 original_rgb=ra["initial_images"],paired_rgb=rb["initial_images"],first_changed_action_step=diff)
        for k in FIELDS:
            row["original_"+SHORT[k]]=ra[k]
            row["paired_"+SHORT[k]]=rb[k]
        row["original_trace_sha256"]=hashlib.sha256(before).hexdigest()
        changes.append(row)
    out.mkdir(exist_ok=True,parents=True)
    dump_csv(out/"repeat.csv",changes)
    for k in SHORT.values():
        print(k, [r["run_id"] for r in changes if r["original_"+k]!=r["paired_"+k]])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=Path("runs"),type=Path)
    ap.add_argument("--out",default=Path("results/experiment-1"),type=Path)
    args=ap.parse_args()
    compare(args.root,args.out)
