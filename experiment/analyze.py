"""Reconstruct outcomes and audit pairing from all 36 trace files."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

METHODS = ("Base","OPG-full","OPG-state")
GEOS = ("off_path","on_path")
TARGETS = ("cookie_box","black_bowl")
FIELDS = ("correct_first_grasp","target_touched","obstacle_contact","task_success","collision_free_success")
SHORT = dict(zip(FIELDS, ("correct","touch","contact","success","clean")))
TARGET_IDS = {"cookie_box":"cookies_1","black_bowl":"akita_black_bowl_1"}


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(folder):
    with open("VLA-pilot-36.csv",encoding="utf-8-sig",newline="") as f:
        plan = list(csv.DictReader(f))
    assert len({r["run_id"] for r in plan})==len(plan)==36
    states,starts,images,noise,refs = {},{},{},{},{}
    rows=[]
    for spec in plan:
        run=spec["run_id"]
        raw=(folder/f"{run}.json").read_bytes()
        packet=json.loads(raw)
        row=packet["result"]
        slot,geo,method=row["init_slot"],row["obstacle"],row["method"]
        assert row["run_status"]=="completed" and row["run_id"]==run
        for k in ("init_slot","noise_seed","suite","target","obstacle","method","mask","gamma","ccr","goal_predicate"):
            assert row[k]==spec[k],(run,k)
        assert row["goal_predicate"]==f"on {TARGET_IDS[row['target']]} plate_1"
        assert (folder/row["video_path"]).stat().st_size>1000
        assert states.setdefault(slot,row["state_snapshot_id"])==row["state_snapshot_id"],run
        assert starts.setdefault(slot,packet["initial_state"])==packet["initial_state"],run
        assert images.setdefault((slot,geo),row["initial_images"])==row["initial_images"],run
        n=row["steps"]
        trace=packet["trace"]
        chunks=packet["inference"]
        assert n==len(trace) and 1<=n<=220 and len(chunks)==math.ceil(n/10)
        for i,q in enumerate(chunks):
            assert noise.setdefault((slot,i),q["noise"])==q["noise"],(run,i)
            assert (q["shift"]==0)==(method=="Base") and math.isfinite(q["shift"])
        assert refs.setdefault((slot,method),chunks[0]["reference"])==chunks[0]["reference"]
        for t,rec in enumerate(trace):
            assert rec["step"]==t and len(rec["act"])==7 and all(map(math.isfinite,rec["act"]))
            if t<n-1:
                assert not rec["goals"][row["goal_predicate"]]
        hits=packet["contacts"]
        assert trace[-1]["hits"]==len(hits)
        assert row["task_success"]==int(trace[-1]["goals"][row["goal_predicate"]])
        assert row["timeout"]==1-row["task_success"] and (not row["timeout"] or n==220)
        assert row["obstacle_contact"]==int(bool(hits))
        assert row["collision_free_success"]==row["task_success"]*(1-row["obstacle_contact"])
        assert row["correct_first_grasp"]==int(row["first_grasp"]==TARGET_IDS[row["target"]])
        row["contact_control_steps"]=len({h[0] for h in hits})
        row["max_penetration_mm"]=round(max([0.]+[-1000*h[2] for h in hits]),4)
        row["contact_parts"]="|".join(sorted(set(h[1] for h in hits)))
        row["other_goal_at_end"]=int(any(v for key,v in trace[-1]["goals"].items() if key!=row["goal_predicate"]))
        # Exploratory diagnostic, distinct from stable grasp and task success.
        first_touch=next((v["held"] for v in trace if v["held"]), [])
        row["first_pinch"]="|".join(sorted(first_touch)) or "none"
        row["correct_first_pinch"]=int(first_touch==[TARGET_IDS[row["target"]]])
        row["initial_changed_channels"]=packet.get("render_check",{}).get("changed_channels",0)
        row["initial_max_delta"]=packet.get("render_check",{}).get("max_delta",0)
        assert row["initial_changed_channels"]<=100 and row["initial_max_delta"]<=2
        row["first_noise"]=chunks[0]["noise"]
        row["trace_sha256"]=hashlib.sha256(raw).hexdigest()
        rows.append(row)
    for slot in ("1","2","3"):
        assert images[(slot,GEOS[0])]!=images[(slot,GEOS[1])]
        assert refs[(slot,"Base")] is None and refs[(slot,"OPG-state")]!=refs[(slot,"OPG-full")]
    assert len(set(states.values()))==3 and len(set(images.values()))==6
    assert len(set(noise[(s,0)] for s in states))==3
    assert len(set(refs[(s,"OPG-full")] for s in states))==1
    return rows


def aggregate(rows):
    counts=[]
    pairs=[]
    lookup={(r["method"],r["obstacle"],r["target"],r["init_slot"]):r for r in rows}
    assert len(lookup)==36
    for m in METHODS:
        for g in (*GEOS,"both"):
            sub=[r for r in rows if r["method"]==m and g in ("both",r["obstacle"])]
            for obj in ("both",*TARGETS):
                a=[r for r in sub if obj in ("both",r["target"])]
                assert len(a)==3*(1+(g=="both"))*(1+(obj=="both"))
                counts.append(dict(method=m,obstacle=g,target=obj,n=len(a),
                       **{SHORT[k]:sum(t[k] for t in a) for k in FIELDS},
                       first_pinch_correct=sum(t["correct_first_pinch"] for t in a),
                       no_grasp=sum(t["first_grasp"]=="none" for t in a),
                       wrong_grasp=sum(t["first_grasp"]!="none" and not t["correct_first_grasp"] for t in a),
                       contact_at_least_2_steps=sum(t["contact_control_steps"]>=2 for t in a),
                       mean_steps=round(mean(t["steps"] for t in a),2),
                       mean_chunk_ms=round(mean(t["latency_ms"] for t in a),1)))
        for slot in ("1","2","3"):
            for target in TARGETS:
                a,b=[lookup[m,g,target,slot] for g in GEOS]
                pairs.append(dict(method=m,init_slot=slot,target=target,off_id=a["run_id"],on_id=b["run_id"],
                    **{f"change_{SHORT[k]}":b[k]-a[k] for k in FIELDS},
                    path_delta_m=round(b["travel_m"]-a["travel_m"],4),
                    clean_off=a["collision_free_success"],clean_on=b["collision_free_success"]))
    lines=["# Experiment 1 · Paired pilot","",
      "Each row below uses six trials from three initial states and two instructions. "
      "The same state and solver noise are reused across conditions. The counts are descriptive.","",
      "| Policy | Barrier | Correct first grasp | Target touched | Barrier contact | Task success | Success without barrier contact | Both requests correctly grasped* |",
      "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in counts:
        if c["target"]=="both" and c["obstacle"]!="both":
            m,g=c["method"],c["obstacle"]
            switch=sum(all(lookup[m,g,o,s]["correct_first_grasp"] for o in TARGETS) for s in ("1","2","3"))
            line=" | ".join(f"{c[k]}/6" for k in SHORT.values())
            lines.append(f"| {m} | {g} | {line} | {switch}/3 |")
    lines+=["","* For a fixed layout and barrier position, both requested objects must be grasped correctly "
            "in their respective trials. A policy that always grasps the same object fails this paired test.","",
            "## Paired changes","",
            "One pair holds the initial state, instruction and solver noise fixed and moves the same box into the approach corridor.",""]
    for m in METHODS:
        a=[p for p in pairs if p["method"]==m]
        loss=sum(p["change_clean"]==-1 for p in a)
        gain=sum(p["change_clean"]==1 for p in a)
        keep=sum(p["clean_off"]*p["clean_on"] for p in a)
        lines.append(f"- **{m}** lost {loss} clean successes, gained {gain} and retained {keep}. Pairs with no clean success in either condition numbered {6-loss-gain-keep}.")
    lines+=["","## Exploratory check","",
            f"The requested object was the first object contacted with both fingers in "
            f"{sum(r['correct_first_pinch'] for r in rows)}/36 episodes. This check was added after inspecting "
            "the first pass. It measures initial targeting, not a stable lift or successful delivery.",
            "", "Three layouts in one task template are insufficient to estimate generalization. "
            "The two masked-text variants also differ in template tokens. Neither the reference stream nor the effects "
            "of its removal identify a pure geometry component. CCR was off throughout. "
            "Only contacts with the designated barrier count in the clean-success endpoint.",
            "","See [episodes](episodes.csv), [paired changes](pairs.csv), [stratified counts](counts.csv), [reruns](repeat.csv) and the [protocol](../../README.md).",""]
    return counts,pairs,"\n".join(lines)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--runs",type=Path,default=Path("runs/pilot"))
    parser.add_argument("--out",type=Path,default=Path("results/experiment-1"))
    args=parser.parse_args()
    data=audit(args.runs)
    counts,pairs,md=aggregate(data)
    args.out.mkdir(parents=True,exist_ok=True)
    dump_csv(args.out/"episodes.csv",data)
    dump_csv(args.out/"counts.csv",counts)
    dump_csv(args.out/"pairs.csv",pairs)
    (args.out/"README.md").write_bytes(md.encode("utf-8"))
    print(md)
