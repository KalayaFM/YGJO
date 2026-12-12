"""Verify feasibility, contact controls and every replay. Requires ffmpeg/ffprobe."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from analyze import audit, GEOS, TARGETS


def validate(root, out):
    checked = json.loads((root/"qualified/check.json").read_text())
    expected={f"{g}-{i}-{obj}" for g in GEOS for i in (1,2,3) for obj in TARGETS}
    assert len(checked)==12 and {v["case"] for v in checked}==expected
    assert all(v["ok"] and v["contacts"]==0 and sum(v["goals"].values())==1 for v in checked)
    probes=json.loads((root/"probe.json").read_text())
    assert [p["case"] for p in probes]==list(GEOS)
    assert probes[0]["first_hit"] is None and probes[1]["first_hit"] is not None
    smoke=json.loads((root/"smoke/smoke.json").read_text())["result"]
    assert smoke["obstacle"]=="plain" and smoke["task_success"] and smoke["correct_first_grasp"]
    hashes={}
    rows=audit(root/"pilot")
    for r in rows:
        case=f"{r['obstacle']}-{r['init_slot']}-{r['target']}"
        q=next(v for v in checked if v["case"]==case)
        assert q["state"]==r["state_snapshot_id"],r["run_id"]
        p=root/"pilot"/r["video_path"]
        info=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
                "-show_entries","stream=width,height,nb_frames,codec_name","-of","json",str(p)]))["streams"][0]
        assert (info["width"],info["height"],info["codec_name"])==(512,256,"h264")
        assert int(info["nb_frames"])==(r["steps"]+1)//2+1
        subprocess.run(["ffmpeg","-v","error","-xerror","-threads","1","-i",str(p),"-f","null","-"],check=True)
        hashes[r["run_id"]]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(hashes)==36
    data=dict(preflight=checked, probes=probes, smoke={k:smoke[k] for k in
              ("steps","first_grasp","task_success","obstacle")}, video_sha256=hashes)
    out.mkdir(exist_ok=True,parents=True)
    (out/"checks.json").write_bytes((json.dumps(data,indent=2)+"\n").encode())
    print("PASS: 12 scripted placements, barrier controls, unmodified goal smoke test, "
          "36 aligned traces and 36 complete H.264 decodes.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("runs"))
    parser.add_argument("--out",type=Path,default=Path("results/experiment-1"))
    args=parser.parse_args()
    validate(args.root,args.out)
