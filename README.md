# YGJO

[实验一中文分析](results/experiment-1/analysis-zh.md) · [Pilot results](results/experiment-1/README.md) · [Episode records](results/experiment-1/episodes.csv)

## Experiment 1 · Language following and obstacle response

Paired LIBERO-CF pilot on a frozen π₀.₅ policy. Each initial state is reused across two feasible requests, two placements of a fixed obstacle and three inference modes. The [36-row run plan](VLA-pilot-36.csv) is immutable. Its blank outcome columns are intentional.

This is an inference intervention study. It does not reproduce the trained CofactVLA model. No model parameters, training data or credentials are distributed here.

### Running the pilot

The experiment uses separate Python environments for MuJoCo and the policy, connected by a private, local subprocess pipe. On a Linux NVIDIA host with EGL, Bash, Python, uv and ffmpeg, run these commands from the repository root. Replace the GPU index with an allocated device. The setup verifies downloaded model and source files by SHA-256. It supports the `HF_ENDPOINT` and `UV_DEFAULT_INDEX` environment variables.

```bash
bash environment/setup.sh
export GPU=0
bash experiment/launch.sh preflight --out runs/qualified
bash experiment/launch.sh probe
bash experiment/launch.sh smoke
bash experiment/launch.sh pilot
python3 experiment/analyze.py --out runs/audit
python3 experiment/verify.py --out runs/audit
python3 experiment/replay.py
```

The pilot automatically resumes completed run IDs in `runs/pilot`. For a distinct experiment use a separate directory with `--out`. Never mix checkpoints or protocols in one directory. The audit requires all 36 JSON traces and MP4 files. Use a browser to open `runs/pilot/index.html` for local, synchronized playback. The files under `runs/` are excluded from Git.

### Protocol

- **Scene** — LIBERO-CF Spatial 01. One instruction requests the cookie box, the other the black bowl next to the plate. A second black bowl is a distractor. Set the completion predicate to the requested object for each episode. The original BDDL alone tests the bowl goal.
- **Pairing** — Use archive indices 0, 1 and 3. Archive index 2 moved the target bowl approximately 52 mm while settling and failed the scripted obstacle check. It was replaced before the 36 model trials. Allow 10 no-op settling steps. Reuse initial states and per-replan Gaussian noise across targets, layouts of the barrier and methods within each slot. Distinct slots have seeds 5101–5103, so slot and noise effects cannot be separated.
- **Geometry** — Insert a static cyan box, 18 × 178 × 148 mm, at table height. Its centre is at x = 0.310 m or −0.119 m, y = 0.050 m. This changes both the visible scene and contact geometry. The scripted pick controller uses privileged object poses only for feasibility checks. The policy receives two RGB views, proprioception and the instruction.
- **Inference** — Use the frozen π₀.₅ LIBERO checkpoint, BF16 configuration, OpenPI LIBERO quantile statistics and PaliGemma SentencePiece tokenization. Use 10 flow steps, an action chunk of length 50, and a 10-step execution horizon at 20 Hz. Stop at the requested success predicate or 220 control steps. No CCR or training. Base disables the released OPG operator. OPG-full applies γ = 2 with the complete text stream masked. OPG-state uses the same operator and scale, with the second prompt rebuilt from an empty task and the true discretized state. This also restores prompt structure and changes token positions.
- **Metrics** — A stable grasp requires both fingers in contact with the same object and a lift over 15 mm for three consecutive control steps. No grasp and wrong object are distinct. Target touch is any gripper contact with the requested object. Barrier contact is detected at physics substeps on robot links, fingers and objects tracked as held. The held flag starts on two-finger contact and clears after release and descent. A clean success requires goal completion and no such contact. Minimum clearance is measured from the gripper centre to the box and cannot substitute for the full-body contact counter. Contact step numbers in the CSV start at zero.
- **Checks** — The scripts verify all 12 goal/geometry/slot combinations, a positive and negative obstacle probe, deterministic repeated Base predictions, distinct masked references and identical sampled noise. The audit cross-checks start hashes, per-step goal flags, collision events and all outcome counts. Row-wise latency averages exclude loading and warm-up.

### Interpreting the comparison

Use pairwise outcomes within each layout. These 36 episodes have only three initial states and one scene template. A failure to lift the requested object can reflect approach or grasp execution. The experiment does not establish that a learned causal component has been isolated. A comparison against a trained baseline and trained CofactVLA would require matched fine-tuning.

### Provenance of the reported run

The first pass used commit `d43cecd`. The first two layouts matched byte for byte at initialization. The audit detected minor EGL rendering variation in layout 3 despite matching simulation states. We retained the first pass, added per-condition initial frame caching in `86cfc6d`, and repeated the entire third layout before scoring. The primary analysis uses P01–P24 from the first pass and P25–P36 from the rerun. No outcomes were used to select individual repeats. Subsequent observations always come from the current closed-loop state. Small rendering differences can accumulate across the rollout.

With both sets of raw logs, `python3 experiment/repeat.py --out runs/audit` compares each of the 12 reruns against `runs/first-pass`. The additional two-finger contact endpoint is exploratory. A pinch on the correct object does not by itself establish a stable grasp.

### Sources

- [VLA-CF](https://github.com/yuffish/VLA-CF/tree/8280a500a01f7f7d45efe202cb416ca362aa8c1a) supplies the scene, initial states and goal predicates.
- [CofactVLA](https://github.com/zhangy0822/CofactVLA/tree/7cbae824f2c55a154340cbf4b52b9125452e124d) supplies the π₀.₅ implementation and OPG.
- [LeRobot π₀.₅ LIBERO](https://huggingface.co/lerobot/pi05_libero_base/tree/5fcf06fc42b6717e22ab885fd381a096574b12c7) supplies the frozen weights.
- [OpenPI](https://github.com/Physical-Intelligence/openpi) provides the reference input convention, [quantile statistics](https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json) and [tokenizer resource](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model).
