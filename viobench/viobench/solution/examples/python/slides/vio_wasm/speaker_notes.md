# Translation scale and ultra WASM — speaker notes

Created 16 November 2026. Twelve slides; approximately 12–15 minutes.

Scope: code-informed explanations of the apparent implementation families. Exact filenames are not linked to a compiler command or source/weights revision by a local build manifest. No new runtime benchmark was run.

## 1. Two ways to improve visual-inertial odometry

The two requested artifacts are translation_scale_normal_new.wasm and ultra_uf2.wasm. This talk explains their apparent implementation families: a learned translation-scale hybrid and a deterministic ultra compute schedule. Binary sizes, hashes, exports and SIMD support are directly inspected. Algorithm settings come from related local source; a build manifest linking these exact filenames to compile flags was not found. Do not interpret normal_new or uf2 as documented version identifiers.

Source: Local WASM artifacts + related C++ implementations; build provenance discussed on slide 12.

## 2. Both modules implement the same sensor-to-pose contract

WASM is the deployment format, rather than the estimation algorithm. The host initializes a reactor, supplies configuration, allocates buffers, and calls step for each frame. Each IMU row holds timestamp, three accelerations and three angular rates as doubles. The source requests 320-pixel image width and tracks at 160 by 120. Output is 13 doubles: position, quaternion in x,y,z,w order, camera-frame linear velocity and camera-frame angular velocity. Pose is relative to the first camera frame. Both inspected artifacts advertise simd128. Fuel measures metered execution work and is not a direct measurement of milliseconds or energy.

Source: solution/runtime/native/viobench_abi.h; both binaries’ export sections; related write_state() functions.

## 3. The shared estimator predicts with IMU and corrects with vision

Startup uses roughly 0.5 seconds of IMU to estimate gravity orientation and, when rest checks pass, gyro bias. At runtime gyro measurements propagate attitude; bias-corrected acceleration and gravity propagate velocity and position. A texture grid chooses small image patches. Gyro rotation predicts their locations, and Lucas–Kanade refines the matches. Rejected matches include weak texture, excessive residual and excessive correction. Matched bearings produce a translation direction and a parallax displacement proxy. An 18-state error-state EKF corrects position, velocity, attitude, accelerometer bias, gyro bias and cloned position. The slide gives the common architecture, not an assertion of exact compiler settings.

Source: 2_deterministic/solution.cpp; solution_ultra.cpp; 3_deterministic_hybrid/common/estimator.inc.

## 4. Vision estimates direction more directly than distance

After rotation compensation, a predicted bearing and its measured bearing span a plane. Their cross product n is a normal perpendicular to camera displacement. Collecting normals gives M=sum(n n^T). The smallest-eigenvalue eigenvector gives the direction u that best satisfies n dot u = 0. A robust residual refit removes poor tracks. Cheirality resolves sign, with an additional nose-first flight prior near the optical axis. The scalar displacement proxy d0 = mean_parallax / focal_length * PAR_SPEED uses a fixed depth-like factor. Parallax and focal length are both in tracking pixels. This gives an approximate displacement in meters, not guaranteed metric scale. Low parallax triggers a small-displacement update.

Source: Related direction_update() / direction_update_short() implementations; PAR_SPEED default = 8.0.

## 5. translation_scale learns one bounded correction

The wrapper selects HYBRID_MODE 5. Eight normalized estimator features enter an 8→8 ReLU→1 MLP. There are 64+8+8+1=81 learned weights and biases, plus feature normalization constants. The scalar output is a log multiplier, clamped to approximately plus or minus ln(2), then exponentiated. The resulting multiplier is bounded to about 0.5–2. The corrected displacement measurement is fused along u through the existing EKF. Existing noise scales with corrected displacement, so the measurement variance changes indirectly; this is not a separate learned confidence network. Patch selection, tracking and direction fitting remain classical. Weights and inference loops compile into C++; no Python inference runs in the WASM.

Source: models/translation_scale/solution.cpp + weights.h; common/network.h; estimator.inc: HYBRID_MODE == 5.

## 6. The network uses motion statistics, not image pixels

The exact eight features are (parallax/f)*100, sqrt(q)*3, tracked_count/N_TRACK, inlier_count/N_TRACK, predicted displacement norm, speed/5, angular-speed norm, and time since clone/0.3. The network additionally standardizes these using saved means and inverse standard deviations. q is the direction-fit eigenvalue quality ratio. The training target is log of ground-truth displacement projected onto u divided by d0, clipped to ±ln(2). Windows must have positive along-direction displacement and sufficiently consistent direction. Ground truth supplies training labels only. The included training metadata may describe newer weights than these exact binaries; it is not a verified build manifest.

Source: estimator.inc: features[8]; common/network.h; train.py: translation_scale target and valid-window mask.

## 7. ultra reduces the visual budget and stages expensive work

The available ultra source defines ULTRA=1, ULTRA_SPLIT=1, RANK_SPLIT=4, SPLIT=3, KF_LEN=5, N_TRACK=9, MIN_TRACKS=4, GRID_X=12, GRID_Y=8 and P_FLOAT=1. It disables the vision gyro-bias update with ROT_FROM_VISION=0. It retains gyro bias in the estimator; disabling this visual correction does not remove IMU use. SIMD helps pixel and patch calculations. Covariance propagation is split across two calls; measurement rows are formed and applied on separate frames. The binary names float covariance helpers, consistent with this source family. Exact uf2 flags are unrecorded. Header fuel numbers are historical comments, not measurements of the provided artifact.

Source: 2_deterministic/solution_ultra.cpp: opening defines, ULTRA schedule, float covariance functions.

## 8. The ultra schedule keeps one heavy stage on each frame

For the available defaults: H=1, R=4, S=3, C0=6, T0=11, D=14 and WIN=18. Phases 0–3 rank candidates. Phases 4–5 propagate covariance and clone position. Phases 6–8 cut the three template subsets. Phases 9–10 propagate covariance ahead of tracking. Phases 11–13 track subsets. Phase 14 computes direction and queues rows; phases 15–16 apply the row groups, and phase 17 applies the weak velocity prior. The final row stage also injects corrections. IMU integration and pose output continue every frame. The illustrated cycle is 18 delivered frames, not 18 IMU samples. At an assumed 20 camera Hz the full schedule spans 0.90 seconds; that is a cycle time, not the latency of each pose output. Compile-time overrides could change the schedule. The diagram uses equal-width stage groups; durations are given by their phase labels.

Source: solution_ultra.cpp: step(), ULTRA branch; timeline derived from its opening source defaults.

## 9. The methods optimize different parts of the same estimator

The table compares source families, not a proven exact rebuild. The scale hybrid uses the normal baseline defaults of 20 target patches, a 16×11 candidate grid, and double covariance. Ultra uses 9 patches, a 12×8 grid and float covariance. The hybrid adds an 81-parameter MLP; ultra remains deterministic without a learned component. Both use compile-time control of schedules and thresholds. Exact artifact sizes are 60,239 and 56,555 bytes respectively, or 58.83 and 55.23 KiB. File size is separate from runtime fuel, memory usage, latency and accuracy. Neither approach establishes a winner without a matched evaluation.

Source: Related source defaults; artifact sizes measured directly from wasm/*.wasm.

## 10. Read accuracy and compute metrics together

The repository historical table reports mean Sim(3) ATE 0.46748 m for the deterministic baseline and 0.40641 m for translation_scale on ten public 60-second episodes. However unaligned RMSE is 1.37939 m versus 2.00255 m: lower aligned error does not imply better metric trajectory accuracy. The report explicitly predates baseline adaptation and is not tied by hash to the supplied files. No matched verified ultra result was found. Sim(3) aligns rotation, translation and a global scale. Report unaligned error alongside it to expose scale issues. Measure maximum as well as mean fuel; include completion rate. Low texture/parallax, wrong motion sign, scene-depth shift and initialization while moving can degrade either method. Scale corrections are bounded and ultra has fewer tracks and slower visual corrections.

Source: 3_deterministic_hybrid/public_60s_comparison.md (explicitly historical); source priors and gates.

## 11. Two complementary ideas to remember

The learned-scale method adds a narrow, bounded learned measurement correction to a classical visual-inertial estimator. Ultra reduces the measurement budget and schedules heavy work across frames, trading visual update cadence and redundancy for lower peak compute. Both preserve inertial prediction and the camera-pose ABI. The methods are conceptually complementary, but no combined model is evaluated here. Use a hash-linked build and matched end-to-end benchmark before choosing between the supplied modules.

Source: Synthesis of the inspected source and artifacts; no new runtime benchmark performed.

## 12. Evidence and reproducibility

The artifact manifest records full SHA-256 digests and parsed exports/custom metadata. Both copies in wasm/ and 2_deterministic/wasm/ have identical hashes for each name. The binary names show direction_update, kf_propagate and rank_slice functions; ultra also exposes float covariance helper names. Both advertise simd128 and Clang 23.1.0-wasi-sdk. These observations support, but do not prove, mapping every source default to these exact artifacts. No build manifest was found for the suffixes normal_new or uf2, and no exact source rebuild was performed. The deck’s algorithm explanation therefore uses related local implementation families and labels exact artifact facts separately. For exact attribution, record source revision, weight hash, compiler command and artifact hash together.

Source: All references are local repository files; full paths, hashes and source notes in speaker_notes.md / evidence.json.

## Exact artifact evidence

```json
{
  "scope": "Binary inspection and related source explanation; no exact rebuild or runtime benchmark.",
  "artifacts": [
    {
      "path": "wasm/translation_scale_normal_new.wasm",
      "bytes": 60239,
      "sha256": "80553ee23d4824f37e2877eb6a487503ec049b053b9e3d7b6d5152551f1de5bc",
      "exports": [
        {
          "name": "memory",
          "kind": 2,
          "index": 0
        },
        {
          "name": "_initialize",
          "kind": 0,
          "index": 1
        },
        {
          "name": "abi_version",
          "kind": 0,
          "index": 2
        },
        {
          "name": "alloc",
          "kind": 0,
          "index": 3
        },
        {
          "name": "frame_width",
          "kind": 0,
          "index": 4
        },
        {
          "name": "init",
          "kind": 0,
          "index": 5
        },
        {
          "name": "step",
          "kind": 0,
          "index": 7
        }
      ],
      "custom_sections": [
        "name",
        "producers",
        "target_features"
      ],
      "duplicate_matches": true
    },
    {
      "path": "wasm/ultra_uf2.wasm",
      "bytes": 56555,
      "sha256": "e2b693b55ec5a5c31a51ddafafc9970913fe78e7fb2745851b5773f03f90093a",
      "exports": [
        {
          "name": "memory",
          "kind": 2,
          "index": 0
        },
        {
          "name": "_initialize",
          "kind": 0,
          "index": 1
        },
        {
          "name": "abi_version",
          "kind": 0,
          "index": 2
        },
        {
          "name": "alloc",
          "kind": 0,
          "index": 3
        },
        {
          "name": "frame_width",
          "kind": 0,
          "index": 4
        },
        {
          "name": "init",
          "kind": 0,
          "index": 5
        },
        {
          "name": "step",
          "kind": 0,
          "index": 7
        }
      ],
      "custom_sections": [
        "name",
        "producers",
        "target_features"
      ],
      "duplicate_matches": true
    }
  ]
}
```

## Source paths

- `2_deterministic/solution.cpp`
- `2_deterministic/solution_ultra.cpp`
- `3_deterministic_hybrid/models/translation_scale/solution.cpp`
- `3_deterministic_hybrid/models/translation_scale/weights.h`
- `3_deterministic_hybrid/common/estimator.inc`
- `3_deterministic_hybrid/common/network.h`
- `3_deterministic_hybrid/train.py`
- `3_deterministic_hybrid/public_60s_comparison.md`
- `../../runtime/native/viobench_abi.h` (relative to the Python examples root).
