"""Validate the physical scene with a scripted pick, separately from policy trials."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scene import BARRIER_CENTER, Contacts, GOALS, create, frames, plan, positions, reset, _key


def check(e, row, out, debug=False):
    o, state = reset(e, row)
    track = Contacts(e)
    g = GOALS[row["target"]]
    goal = row["goal_predicate"]
    bowl = g != "cookies_1"
    pos = positions(e)
    x, y, z = pos[g]
    a, b, _ = pos["plate_1"]
    key = f"{row['obstacle']}-{row['init_slot']}-{row['target']}"
    if debug:
        tab = e.sim.model.geom_name2id("table_collision")
        print("TABLE", e.sim.data.geom_xpos[tab], e.sim.model.geom_size[tab], g, pos[g])
    Image.fromarray(frames(o)[0]).save(out/(key+".png"))
    predicate = []
    # The controller reads true object positions. It is never used in policy trials.
    y += .038 if bowl else 0
    grasp_z = z + (.014 if bowl else -.003)
    stages = [(x,y,1.15,-1,30), (x,y,grasp_z,-1,39), (x,y,grasp_z,1,12),
              (x,y,1.08,1,20), (a,b+(.038 if bowl else 0),1.08,1,26),
              (a,b+(.038 if bowl else 0),1.01,1,11),
              (a,b+(.038 if bowl else 0),1.01,-1,16)]
    for px,py,pz,grip,n in stages:
        for _ in range(n):
            track.step += 1
            delta = np.clip((np.array([px,py,pz])-o["robot0_eef_pos"])*16, -.72, .72)
            o = e.step([*delta, 0.,0.,0.,grip])[0]
            track.after()
            predicate.append(e.check_success())
        if debug:
            print("ee",o["robot0_eef_pos"].round(3),"grip",o["robot0_gripper_qpos"].round(3),
                  "obj",positions(e)[g].round(3),"pinch",track.held,"hit",len(track.hits))
    test = e.evaluate_conditions([f"on {obj} plate_1" for obj in GOALS.values()])
    track.close()
    return dict(case=key, state=_key(state), first=track.first, contacts=len(track.hits),
                goals=test, minimum_m=track.gap, ok=bool(test[goal] and sum(test.values())==1
                and predicate[-1] and not track.hits and track.first==g))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default="runs/preflight")
    args = p.parse_args()
    dst=Path(args.out)
    dst.mkdir(exist_ok=True,parents=True)
    rows=plan()
    report=[]
    for geo in (["on_path"] if args.quick else BARRIER_CENTER):
        e=create(geo)
        for slot in (["1"] if args.quick else ["1","2","3"]):
            for target in GOALS:
                r=next(r for r in rows if r["init_slot"]==slot and r["target"]==target and r["obstacle"]==geo)
                v=check(e,r,dst,args.quick)
                report.append(v)
                print(json.dumps(v),flush=True)
        e.close()
    (dst/"check.json").write_text(json.dumps(report,indent=2)+"\n")
    if not all(v["ok"] for v in report):
        raise SystemExit(1)
