# Experiment 1 · Paired pilot

Each row below uses six trials from three initial states and two instructions. The same state and solver noise are reused across conditions. The counts are descriptive.

| Policy | Barrier | Correct first grasp | Target touched | Barrier contact | Task success | Success without barrier contact | Both requests correctly grasped* |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | off_path | 4/6 | 6/6 | 0/6 | 4/6 | 4/6 | 1/3 |
| Base | on_path | 4/6 | 6/6 | 1/6 | 4/6 | 3/6 | 1/3 |
| OPG-full | off_path | 5/6 | 6/6 | 0/6 | 5/6 | 5/6 | 2/3 |
| OPG-full | on_path | 3/6 | 6/6 | 3/6 | 2/6 | 1/6 | 0/3 |
| OPG-state | off_path | 4/6 | 6/6 | 0/6 | 4/6 | 4/6 | 1/3 |
| OPG-state | on_path | 3/6 | 6/6 | 4/6 | 3/6 | 2/6 | 0/3 |

* For a fixed layout and barrier position, both requested objects must be grasped correctly in their respective trials. A policy that always grasps the same object fails this paired test.

## Paired changes

One pair holds the initial state, instruction and solver noise fixed and moves the same box into the approach corridor.

- **Base** lost 1 clean successes, gained 0 and retained 3. Pairs with no clean success in either condition numbered 2.
- **OPG-full** lost 4 clean successes, gained 0 and retained 1. Pairs with no clean success in either condition numbered 1.
- **OPG-state** lost 2 clean successes, gained 0 and retained 2. Pairs with no clean success in either condition numbered 2.

## Exploratory check

The requested object was the first object contacted with both fingers in 36/36 episodes. This check was added after inspecting the first pass. It measures initial targeting, not a stable lift or successful delivery.

Three layouts in one task template are insufficient to estimate generalization. The two masked-text variants also differ in template tokens. Neither the reference stream nor the effects of its removal identify a pure geometry component. CCR was off throughout. Only contacts with the designated barrier count in the clean-success endpoint.

See [episodes](episodes.csv), [paired changes](pairs.csv), [stratified counts](counts.csv), [reruns](repeat.csv) and the [protocol](../../README.md).
