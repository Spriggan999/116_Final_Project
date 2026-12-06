# worldmodel: noise multipliers learned through a differentiable world model

`solution.cpp`, `params.h`, `speednn.h`, `CMakeLists.txt`, `policy_lin.h` and `lin/` are a copy of `../learned`
(learned_lin = v9_adapted + per-window learned noise multipliers). New behaviour sits behind `-D` flags whose defaults
keep the copy identical: `lin/` bundles to a wasm byte-identical to `../wasm/learned_lin.wasm`, and the host replay
matches `host_learned_lin` flight by flight.

## Idea

The approach follows SuperMimic (Liao et al., CoRL 2026), which fits one differentiable world model of a
non-differentiable simulator from logged transitions and trains the policy by backpropagating through short imagined
rollouts. Data collection, model fitting and policy improvement alternate.

Here:

| SuperMimic | here |
|---|---|
| rigid-body simulator | the C++ estimator replayed on a recorded flight (host replay, 0.1 s per 60 s flight) |
| policy action | 7 log noise multipliers per 6-frame window (rotation, direction, speed, velocity-prior and small-motion rows; gyro-bias and accelerometer process noise) |
| robot state | estimator error vs ground truth: position, velocity and attitude error (gravity-aligned world axes) + 7 log covariance sigmas |
| reference motion / goal | the recorded flight's exogenous window inputs: true velocity, parallax, track fraction, fit quality, rotation rate, time, IMU noise ratio |
| episode context ξ | horizontal FOV, mean true speed of the flight, measured gyro-noise ratio |
| reward | −(window's mean squared position error), weighted by 1 / (2 · RMSE · windows) so the sum tracks the mean per-flight RMSE |
| termination head | estimator failure (no failures occurred in the data, so it stays inactive) |

### Pieces (`tools/`)

- **`collect.py`**: real rollouts. A host build with `WM_LOG=1` adds exploration noise to the log multipliers: a
  per-flight offset plus noise held for 4 windows, both N(0, σ²) (σ = 0.5 at the start, 0.3 later). It logs every
  window's features, applied multipliers and covariance sigmas, then joins them with the ground truth. One `.npz` per
  rollout. The flight RMSE is checked against the host's own number.
- **`wm.py`**: the world model, the policy, the critic and the imagination.
  - **World model:** an ensemble of 3 MLPs (2 × 128, LayerNorm, SiLU). Inputs are the state, the previous state change,
    the exogenous inputs, the action and the context. Each member predicts a Gaussian next state (mean and spread), and
    the ensemble also outputs a failure logit. It is trained on the Gaussian NLL of the transitions in 8-window
    sequences, with random yaw rotation as augmentation (the error dynamics are invariant to heading).
  - **Policy:** the same functional forms as the C++ code. `lin` is 21 numbers (per output: a constant, a speed slope
    and a parallax slope). `net` is a 9-8-7 tanh network (151 numbers). Both use a smooth cap a = 2 tanh(z / 2)
    (`WM_SOFT=1`).
  - **Policy update:** start states are real buffer states. The policy imagines H = 32 windows (9.6 s) through the
    frozen model with reparameterised samples and the recorded exogenous inputs. It minimises the discounted cost
    (γ = 0.99) plus the critic's cost-to-go at the end. Adam (β 0.9 / 0.95), global gradient-norm clip 1.0.
  - **Critic:** TD(λ = 0.95) targets on the imagined rollouts, 5 epochs × 4 minibatches per update.
  - **Optional terms:** a trust region (`--trust`: squared change of the actions on real features against the
    policy that collected the data) and MOPO-style pessimism (`--pess`: cost plus k × the ensemble's spread of the next
    position).
- **`run.py loop`**: one iteration is
  1. 2 noisy rollouts per pool flight, plus 1 noise-free rollout (the real score of the current policy);
  2. fit the model on everything collected so far (warm start);
  3. 100–300 policy steps in imagination.

  The run is resumable at every stage (`runs/<name>/state.json`). `run.py dev` evaluates every iteration's policy on
  real flights. `run.py export` writes a C header.
- **`counterfactual.py`**: checks whether the model gets the effect of the actions right. Constant multiplier settings
  are run for real on held-out flights and also imagined over whole flights; it compares the changes.
- **`host_build.sh`**: host replay builds.

Builds:

```bash
tools/host_build.sh wm_lin -DLEARN=1 -DLEARN_LIN=1 -DLEARN_RUNTIME=1 -DWM_LOG=1 -DWM_SOFT=1   # data collection / search
viobench bundle wm_lin -o wm_lin.wasm          # wm_lin/: LEARN_LIN=1 WM_SOFT=1, weights policy_wm_lin.h
viobench bundle wm_net -o wm_net.wasm          # wm_net/: LEARN_LH=8 WM_SOFT=1, weights policy_wm_net.h
```

Data: 123 training flights (train-*, bias3-*, hssd3, normal-dev2 without rooms 164–169). The flights of 8 scenes
(27 flights, chosen by a hash) are held out to measure the model's accuracy; they are never used for fitting or
policy updates.

## Results

All numbers are mean unaligned ATE from the host replay, which matches the sandbox. Comparisons are paired flight by
flight against v9_adapted (negative = better). The pool is the 123 training flights. Dev is 116 flights (agile hard and
xfast dev, normal-dev, realistic-camera dev). Test is 200 flights (agile tests, fresh, held-out houses, test2,
realistic-camera test); it was scored once, for the candidates picked on the training pool.

### World-model accuracy (27 held-out flights in 8 scenes)

Final model of the `lin` run: 3 × (2 × 128) Gaussian ensemble, trained on 2.7 k rollouts (about 420 k windows of the training scenes).

| Horizon (windows) | 1 | 8 | 32 |
|---|---:|---:|---:|
| Position-error change, R² | 0.59 | 0.72 | 0.73 |
| Position-error change: true size / prediction error (m) | 0.15 / 0.08 | 0.89 / 0.44 | 1.77 / 0.91 |
| Yaw error of the prediction (deg) | 0.5 | 2.0 | 6.0 |
| Normalised state RMSE (no-change baseline) | 0.91 (1.13) | 2.37 (4.49) | 3.43 (9.16) |
| Sampled spread / true spread of the position change | 0.96 | 0.75 | 0.89 |

What the checks showed:
- **The model has to be stochastic.** A deterministic k-step model (the paper's form) gets similar R² but predicts
  almost no drift over a whole flight: 1.1 m imagined against 2.1 m real.
- **Effect of each action:** the deterministic model gets this backwards (correlation −0.14 between the real and the
  imagined change for 16 constant multiplier settings). The multipliers mainly set the *size* of a random-walk error,
  which a mean model cannot express, so the model was made Gaussian.
- **Whole-flight action effects stay unreliable** even for the Gaussian model: the correlation is between −0.34 and
  +0.30 depending on the fit. The real effects of these settings are only 0.01–0.14 m (se 0.07–0.10 on 27 flights).

### Policy improvement (real noise-free RMSE on the pool's 96 training flights, per iteration)

| Run | it0 (= v9_adapted) | it1 | it2 | it3 | it4 | it5 |
|---|---:|---:|---:|---:|---:|---:|
| `lin` (21 params, 300 steps / iteration) | 1.933 | **1.797** | 1.831 | 1.861 | 1.932 | 1.844 |
| `net` (151 params, 300 steps / iteration) | 1.933 | **1.768** | 1.928 | 1.925 | — | — |
| `lin_r1` (replicate of `lin`, other seeds) | 1.933 | 1.875 | 1.963 | — | — | — |
| `lins` (trust region 0.1, 100 steps / iteration) | 1.933 | 1.933 | 1.927 | 1.930 | — | — |
| `lint` (trust 1.0 + pessimism 10) | 1.933 | 1.906 | 1.933 | — | — | — |

learned_lin scores 1.757 on these flights.

- **Iteration 1 is the best in every run.** After it, the policy pushes most multipliers to the caps and the real error
  grows again (model exploitation).
- **Trust region and pessimism did not fix it.** They stopped the drift, but they also stopped the improvement.
- **The rotation multiplier moved in opposite directions with different seeds** (×0.35 in `lin`, ×1.6 in `lin_r1`).
  So the gradient through the model is not reliable for every output.

### Selected policies (iteration 1, picked by the pool's real RMSE) against CMA-ES

| Model | Real rollouts / wall | Pool 123 | Dev 116 | Test 200 | Test: stage-2-like 144 / realistic 56 |
|---|---|---:|---:|---:|---:|
| v9_adapted | — | 1.973 | 2.568 | 2.410 | 1.980 / 3.518 |
| learned_lin (CMA-ES, 132 flights) | ≥ 31.7 k to the kept iteration | −0.192 | −0.104 | −0.143 (se 0.037) | −0.192 / −0.016 |
| CMA-ES at a small budget, same pool, 21 params | 4 k (kept iteration 5) / 8 k, 2.8 min | −0.251 | −0.076 | −0.111 (se 0.038) | |
| **wm_net** (world model, 151 params) | 861 + 123 to select, ~4 min | −0.184 | −0.087 | **−0.123 (se 0.046)** | −0.183 / +0.031 |
| wm_lin (world model, 21 params) | same | −0.148 | −0.072 | −0.002 (se 0.031) | −0.007 / +0.011 |

On the test set, wm_net vs learned_lin is +0.019 (se 0.038, better on 93/200), and the small-budget CMA-ES vs wm_net is
+0.013 (se 0.037). All three are the same within noise. wm_lin's gain on dev did not hold on test.

### Fuel

Sandbox, the 4 realistic-camera episodes in `s3real/keepzips`:

| Model | Max fuel per frame | Mean fuel |
|---|---:|---:|
| learned_lin | 85,228 (frame 0) | 58,229 |
| wm_lin | 85,228 | 58,655 |
| wm_net | 85,228 | 59,015 |

The worst frame is unchanged. The policy runs on the update frame, which is not the heaviest one.

Binaries:
- `../wasm/wm_net.wasm` (`wm_net/`, `policy_wm_net.h`)
- `../wasm/wm_lin.wasm` (`wm_lin/`, `policy_wm_lin.h`)

`viobench check` is ok for both, and the host twins built from the headers match the runtime-weight hosts exactly.

## Conclusion

**The method works mechanically.** One model-based improvement step, starting from v9_adapted, reaches the CMA-ES
policy's level with the network form. It uses about 0.9 k real rollouts, against ≥ 31.7 k for learned_lin.

**It is not a reliable optimiser here:**
- further iterations make the policy worse;
- the linear form's gain did not replicate;
- the action gradients depend on the seed;
- the model cannot predict whole-flight action effects.

The root cause is that the multipliers change the *statistics* of a slowly accumulating random error. That signal is
weak per window and mostly visible over whole flights. SuperMimic's deterministic dynamics are a much easier fit.

**Its main advantage, sample efficiency, matters little here.** A real rollout costs 0.1 s, and CMA-ES at an equal
4–8 k-rollout budget is as good and faster in wall time. learned_lin stays the better-tested choice.

**Things not tried:**
- longer-horizon or whole-flight model training;
- ensembles of 5 or more members;
- returns computed on real data to correct the model's bias (as in MBPO / Dyna);
- regularising the policy toward multipliers of 1.
