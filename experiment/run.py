"""Closed-loop pilot. Outputs are atomic per run ID and resumable."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

import imageio.v2 as imageio
import msgpack
import numpy as np
from scene import Contacts, GOALS, TASKS, create, reset, frames, proprio, positions, plan, _key


@contextmanager
def worker():
    cmd = [".policy/bin/python","-u",str(Path(__file__).with_name("policy.py"))]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        def predict(job):
            data = msgpack.packb(job, use_bin_type=True)
            p.stdin.write(len(data).to_bytes(4, "little") + data)
            p.stdin.flush()
            size = p.stdout.read(4)
            if len(size)!=4:
                raise RuntimeError(f"policy stopped unexpectedly, status {p.poll()}")
            return msgpack.unpackb(p.stdout.read(int.from_bytes(size,"little")), raw=False)
        try:
            yield predict
        finally:
            p.stdin.close()
            p.wait(timeout=60)


def episode(env, row, out, predict, horizon=220):
    name = row["run_id"]
    target = GOALS[row["target"]]
    o, state = reset(env, row)
    track = Contacts(env)
    cond = [f"on {v} plate_1" for v in GOALS.values()]
    assert not any(env.evaluate_conditions(cond).values())
    st = _key(state)
    start_time = time.perf_counter()
    records, inference, xyz, clip = [], [], [], []
    images = []
    # Match both cameras bit-for-bit across policies and goals. On some EGL
    # drivers, repeated rendering of an identical state differs in a few bytes.
    # Never reuse later views, which depend on this policy's closed-loop actions.
    start = frames(o)
    cache = out / f"start-{st}-{row['obstacle']}.npy"
    if not cache.exists():
        np.save(cache, start, allow_pickle=False)
    shared = np.load(cache, allow_pickle=False)
    assert start.shape == shared.shape and start.dtype == shared.dtype
    diff = np.abs(start.astype(np.int16) - shared)
    render_check = {"rendered":_key(start),"max_delta":int(diff.max()),
                    "changed_channels":int(np.count_nonzero(diff))}
    if diff.max()>2 or np.count_nonzero(diff)>100:
        raise RuntimeError(f"Nontrivial initial view mismatch: {render_check}")
    first_rgb = _key(shared)
    init_q = proprio(o).tolist()
    try:
        for step in range(horizon):
            track.step = step
            xyz.append(o["robot0_eef_pos"].copy())
            if step%2 == 0:
                views = shared if step == 0 else frames(o)
                images.append(np.concatenate(views, axis=1))
            if step%10 == 0:
                pred = predict(dict(frames=views.tobytes(),state=proprio(o).tolist(),
                                    task=TASKS[row["target"]],method=row["method"],
                                    seed=int(row["noise_seed"]),chunk=step//10))
                actions = np.array(pred.pop("actions"))
                assert actions.shape == (10,7) and np.isfinite(actions).all()
                inference.append(pred)
            act = actions[step%10]
            clip.append(float(np.mean(np.abs(act[:6])>1)))
            o,_,_,_ = env.step(act.tolist())
            track.after()
            goals = env.evaluate_conditions(cond)
            success = goals[row["goal_predicate"]]
            assert success == env.check_success()
            records.append(dict(step=step,act=act.tolist(),ee=o["robot0_eef_pos"].tolist(),
                                objs={k:v.tolist() for k,v in positions(env).items() if k in GOALS.values()},
                                goals=goals, hits=len(track.hits), held=sorted(track.held)))
            if success:
                break
    finally:
        track.close()
    images.append(np.concatenate(frames(o), axis=1))
    elapsed = time.perf_counter()-start_time
    hit = bool(track.hits)
    xyz.append(o["robot0_eef_pos"])
    travel = np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()
    video = out/f"{name}.mp4"
    imageio.mimwrite(str(video),images,fps=10,codec="libx264",quality=7,ffmpeg_log_level="error",
                     output_params=["-threads","2"])
    log = out/f"{name}.json"
    result = dict(row, run_status="completed", state_snapshot_id=st, first_grasp=track.first or "none",
                  correct_first_grasp=int(track.first==target), target_touched=int(target in track.touched),
                  obstacle_contact=int(hit), task_success=int(success), collision_free_success=int(success and not hit),
                  timeout=int(not success), min_clearance_m=round(track.gap,6) if track.gap is not None else "",
                  latency_ms=round(float(np.mean([i["ms"] for i in inference])),2), log_path=log.name,
                  video_path=video.name, steps=step+1, initial_images=first_rgb, travel_m=round(float(travel),5),
                  elapsed_s=round(elapsed,2), first_grasp_step=track.grasp_step,
                  first_contact_step=track.hits[0][0] if hit else None, clip_fraction=round(float(np.mean(clip)),5),
                  mean_opg_delta=round(float(np.mean([i["shift"] for i in inference])),5),
                  peak_allocated_gib=round(max(i["peak_gb"] for i in inference),2))
    packet = dict(result=result, render_check=render_check, inference=inference, prompt=TASKS[row["target"]], noise_seed=int(row["noise_seed"]),
                  initial_state=state.tolist(),proprio=init_q,contacts=track.hits,trace=records,
                  utc=datetime.now(timezone.utc).isoformat())
    tmp = log.with_suffix(".tmp")
    tmp.write_text(json.dumps(packet,allow_nan=False))
    tmp.replace(log)
    print(f"{name} {row['method']:9s} {row['target']:10s} {row['obstacle']:8s} "
          f"first={result['first_grasp']} S={int(success)} C={int(hit)} steps={step+1} "
          f"episode={elapsed:.2f}s chunk={result['latency_ms']:.0f}ms",flush=True)
    return packet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",default="runs/pilot")
    ap.add_argument("--smoke",action="store_true",help="Only run the original bowl goal without a barrier")
    ap.add_argument("--ids",nargs="+")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    rows=plan()
    if args.smoke:
        rows=[dict(next(r for r in rows if r["method"]=="Base" and r["target"]=="black_bowl"),
                   obstacle="plain",run_id="smoke")]
    if args.ids:
        rows=[r for r in rows if r["run_id"] in args.ids]
        assert len(rows)==len(set(args.ids))
    envs={}
    pending=[r for r in rows if not (out/(r["run_id"]+".json")).exists()]
    if not pending:
        print("No pending episodes.")
        return
    print(f"Pending {len(pending)} episodes",flush=True)
    try:
        with worker() as predict:
            for row in pending:
                geo=row["obstacle"]
                if geo not in envs:
                    envs[geo]=create(geo)
                if row is pending[0]:
                    # Discard compilation, weight loading and first-call overhead.
                    o,_=reset(envs[geo],row)
                    req = dict(frames=frames(o).tobytes(),state=proprio(o).tolist(),
                               task=TASKS[row["target"]],seed=9898,chunk=0)
                    checks={}
                    for method in ("Base","OPG-full","OPG-state","Base"):
                        ans=predict(dict(req,method=method))
                        if method in checks:
                            np.testing.assert_allclose(ans["actions"],checks[method]["actions"],atol=1e-5)
                        checks[method]=ans
                    assert len({a["noise"] for a in checks.values()})==1
                    assert checks["OPG-full"]["reference"]!=checks["OPG-state"]["reference"]
                    assert all(checks[k]["shift"]>0 for k in ("OPG-full","OPG-state"))
                    print("Noise, reference masks, repeated Base and finite actions checked.",flush=True)
                episode(envs[geo],row,out,predict)
    finally:
        for env in envs.values():
            env.close()


if __name__=="__main__":
    main()
