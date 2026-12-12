# YGJO

## Experiment 1 · Language following and obstacle response

Paired LIBERO-CF pilot on a frozen π₀.₅ policy. Each initial state is reused across two feasible requests, two placements of a fixed obstacle and three inference modes. The [36-row run plan](VLA-pilot-36.csv) is immutable. Its blank outcome columns are intentional.

This is an inference intervention study. It does not reproduce the trained CofactVLA model. No model parameters, training data or credentials are distributed here.

### Sources

- [VLA-CF](https://github.com/yuffish/VLA-CF/tree/8280a500a01f7f7d45efe202cb416ca362aa8c1a) supplies the scene, initial states and goal predicates.
- [CofactVLA](https://github.com/zhangy0822/CofactVLA/tree/7cbae824f2c55a154340cbf4b52b9125452e124d) supplies the π₀.₅ implementation and OPG.
- [LeRobot π₀.₅ LIBERO](https://huggingface.co/lerobot/pi05_libero_base/tree/5fcf06fc42b6717e22ab885fd381a096574b12c7) supplies the frozen weights.
