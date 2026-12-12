"""Paired robot scene for the frozen-policy pilot. SI units throughout."""
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
from unittest.mock import patch
from xml.etree.ElementTree import SubElement
from zipfile import ZipFile

import mujoco
import numpy as np
from libero.libero.envs import OffScreenRenderEnv, TASK_MAPPING

BENCH = Path("deps/VLA-CF/libero/libero").resolve()
SUITE = "libero_cf_spatial"
TASK = "01-pick_up_the_cookie_box_and_place_it_on_the_plate"
GOALS = {"cookie_box": "cookies_1", "black_bowl": "akita_black_bowl_1"}
TASKS = {"cookie_box": "pick up the cookie box and place it on the plate",
         "black_bowl": "pick up the black bowl next to the plate and place it on the plate"}
INIT_SHA = "cbbc73792ce546c9bec181fd328a411d3183074840b282671dee481511381d0a"
# Zero-based state 2 shifts the bowl by 52 mm during settling and fails the
# scripted no-contact check. Slot 3 uses the next archive entry, before inference.
STATE_INDICES = (0, 1, 3)
# Same thin barrier in both settings, front of the common approach to both targets.
BARRIER_CENTER = {"off_path": (0.31, 0.05), "on_path": (-0.119, 0.05)}
HALF_SIZE = (0.009, 0.089, 0.074)
NOOP = [0.0] * 6 + [-1.0]


def plan():
    with open("VLA-pilot-36.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    conditions = json.loads((BENCH/"conditions"/f"{SUITE}.json").read_text())[f"{SUITE}/{TASK}.bddl"]
    assert len({r["run_id"] for r in rows}) == len(rows) == 36
    assert len({(r["init_slot"], r["target"], r["obstacle"], r["method"]) for r in rows}) == 36
    for r in rows:
        assert r["suite"] == SUITE and r["task_template"] == TASK
        assert r["goal_predicate"] == f"on {GOALS[r['target']]} plate_1" and r["goal_predicate"] in conditions
        assert r["obstacle"] in BARRIER_CENTER and int(r["noise_seed"]) == 5100 + int(r["init_slot"])
        assert r["ccr"] == "0"
    return rows


def starts():
    p = BENCH/"init_files"/SUITE/f"{TASK}.pruned_init"
    if hashlib.sha256(p.read_bytes()).hexdigest() != INIT_SHA:
        raise ValueError("Use the pinned VLA-CF initial states")
    # This exact torch archive contains only one NumPy array and no tensor storages.
    with ZipFile(p) as z:
        states = pickle.loads(z.read("archive/data.pkl"))
    assert states.shape == (50, 92) and np.isfinite(states).all()
    return states


def create(geometry):
    cls = TASK_MAPPING["libero_tabletop_manipulation"]
    original = cls._load_model

    def with_barrier(self):
        original(self)
        x, y = BARRIER_CENTER[geometry]
        b = SubElement(self.model.worldbody, "body", name="pilot_barrier",
                       pos=f"{x} {y} {self.table_offset[2] + HALF_SIZE[2]}")
        for group, name in enumerate(("obstacle_contact", "obstacle_visual")):
            flag = str(1 - group)
            SubElement(b, "geom", name=name, type="box", size=" ".join(map(str, HALF_SIZE)),
                       group=str(group), rgba="0.04 0.55 0.67 1", contype=flag, conaffinity=flag)

    kwargs = dict(bddl_file_name=str(BENCH/"bddl_files"/SUITE/f"{TASK}.bddl"),
                  hard_reset=False, camera_heights=256, camera_widths=256,
                  render_gpu_device_id=int(os.environ["MUJOCO_EGL_DEVICE_ID"]))
    if geometry == "plain":
        return OffScreenRenderEnv(**kwargs)
    with patch.object(cls, "_load_model", with_barrier):
        return OffScreenRenderEnv(**kwargs)


def reset(env, row):
    idx = STATE_INDICES[int(row["init_slot"]) - 1]
    np.random.seed(9700 + idx)
    env.seed(9700 + idx)
    # Direct reset avoids the benchmark wrapper's unbounded retry on arbitrary exceptions.
    env.env.reset()
    env.set_success_any_conditions([row["goal_predicate"]])
    env.set_init_state(starts()[idx])
    for _ in range(10):
        obs = env.step(NOOP)[0]
    assert not env.check_success()
    state = env.get_sim_state().copy()
    assert np.isfinite(state).all()
    return obs, state


def frames(o):
    return np.ascontiguousarray(np.stack([o[k][::-1, ::-1] for k in
        ("agentview_image", "robot0_eye_in_hand_image")]))


def proprio(o):
    q = o["robot0_eef_quat"].copy()
    w = np.clip(q[3], -1, 1)
    den = np.sqrt(1 - w*w)
    axis_angle = q[:3] * (2*np.arccos(w)/den) if den > 1e-8 else np.zeros(3)
    return np.r_[o["robot0_eef_pos"], axis_angle, o["robot0_gripper_qpos"]].astype("float32")


def positions(env):
    return {k: env.sim.data.body_xpos[v].copy() for k, v in env.env.obj_body_id.items()}


def _key(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:16]


class Contacts:
    """Check barrier contacts at physics substeps, grasp state at control frequency."""
    def __init__(self, env):
        self.env = env
        s = env.sim
        self.m, self.d = s.model._model, s.data._data
        self.wall = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_contact")
        self.geoms = [self.m.body(int(b)).name for b in self.m.geom_bodyid]
        self.finger = {i: finger for finger in (1, 2) for i in range(self.m.ngeom)
                       if self.m.geom(i).name.startswith(f"gripper0_finger{finger}_")}
        self.robot = {i for i, n in enumerate(self.geoms) if n.startswith(("robot0_", "gripper0_"))
                      and (self.m.geom_contype[i] or self.m.geom_conaffinity[i])}
        self.items = {i: name for name, b in env.env.obj_body_id.items()
                      if name not in ("plate_1", "wooden_cabinet_1", "flat_stove_1")
                      for i in np.flatnonzero(self.m.geom_bodyid == b)}
        self.start = positions(env)
        self.touched = set()
        self.first = None
        self.count = {}
        self.held = set()
        self.step = -1
        self.hits = []
        self.gap = None
        self.grasp_step = None
        self._orig = s.step
        self.sample()
        if self.hits:
            raise ValueError(f"initial obstacle contact: {self.hits}")
        if self.wall >= 0:
            assert not any(self.wall in c.geom for c in self.d.contact)
        s.step = self.substep

    def close(self):
        self.env.sim.step = self._orig

    def substep(self):
        self._orig()
        self.sample()

    def sample(self):
        for contact in self.d.contact:
            a, b = map(int, contact.geom)
            if self.wall in (a, b):
                other = a if b == self.wall else b
                if other in self.robot or self.items.get(other) in self.held:
                    self.hits.append([self.step, self.geoms[other], float(contact.dist)])
            if a in self.items and self.geoms[b].startswith("gripper0_"):
                self.touched.add(self.items[a])
            if b in self.items and self.geoms[a].startswith("gripper0_"):
                self.touched.add(self.items[b])

    def after(self):
        # Persistent two-finger contact with at least 15 mm of lift.
        fingers = {}
        for c in self.d.contact:
            a, b = map(int, c.geom)
            for x, y in ((a, b), (b, a)):
                if x in self.items and y in self.finger:
                    fingers.setdefault(self.items[x], set()).add(self.finger[y])
        now = positions(self.env)
        for k in self.start:
            f = fingers.get(k, set())
            pinch = f == {1, 2}
            lifted = now[k][2] - self.start[k][2] > 0.015
            self.count[k] = self.count.get(k, 0) + 1 if pinch and lifted else 0
            if pinch:
                self.held.add(k)
            elif not lifted:
                self.held.discard(k)
            if self.count[k] >= 3 and self.first is None:
                self.first, self.grasp_step = k, self.step
        if self.wall >= 0:
            # Distance from grip centre to the box. A separate substep-level
            # contact check above covers the full body, fingers and carried object.
            centre = self.d.site_xpos[self.env.robots[0].eef_site_id]
            gap = np.abs(centre - self.d.geom_xpos[self.wall]) - self.m.geom_size[self.wall]
            g = float(np.linalg.norm(np.maximum(gap, 0)))
            self.gap = min(g, self.gap) if self.gap is not None else g
