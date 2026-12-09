// HyperDrone World specification of the challenge's data generator; rendered from hyperdrone_world.h.in by
// viobench.tools.datasets.generate.simulation (the placeholders become numbers) and handed to hyperdrone.Config(spec_header=...).
// The content hash of the rendered file is part of the JIT key: every distinct configuration compiles once.
//
// Preset x500_fpv_imu (200 Hz IMU in the dynamics state chain, FPV camera), visual-inertial localization task
// (autopilot flies a random waypoint route), rendering every IMU step so the data pipeline can integrate any shutter
// time itself (viobench.tools.datasets.generate.camera), a hover at the start of each episode, randomised horizontal FOV,
// and a route length that the generator scales with the episode duration (the preset's EPISODE_STEP_LIMIT is not
// enforced anywhere; the generator steps for as long as it wants).
#pragma once
#include <rl_tools/rl/environments/hyperdrone/presets.h>
#include <rl_tools/rl/environments/hyperdrone/operations_cpu.h>
// the environment only includes a task's operations for its built-in task selection; a user World brings its own
#include <rl_tools/rl/environments/hyperdrone/tasks/visual_inertial_localization/visual_inertial_localization.h>
#define VIOL_YAW_SEG 3.14159
#define VIOL_YAW_SPIN 0.0
#include "/var/tmp/realism-94445/learnprior/autopilot/tracking_yaw.h"
#include <rl_tools/rl/environments/hyperdrone/tasks/visual_inertial_localization/operations_cpu.h>
#include <cstddef>

namespace hyperdrone_user {
    using T = float;
    using TI = std::size_t;
    namespace hyperdrone = rl_tools::rl::environments::hyperdrone;


    struct DYN: hyperdrone::presets::x500_fpv_imu::DynamicsStaticParameters<T, TI> {
        using BASE = hyperdrone::presets::x500_fpv_imu::DynamicsStaticParameters<T, TI>;
        using PT = typename BASE::PARAMETERS_TYPE;
        static constexpr typename PT::IMU imu = {
                {{ {0, (T)0.28}, {(T)0.2, (T)0, (T)0.001} }},
                {{ {0, (T)0.07}, {(T)(0.02 * 2.5), (T)0, (T)0.0006} }}
        };
        static constexpr typename PT::Disturbances disturbances = {{0, (T)1.5}, {0, 0}};
        static constexpr PT PARAMETER_VALUES = {{{BASE::dynamics, BASE::integration, BASE::mdp}, imu}, disturbances};
    };
    struct SPEC: hyperdrone::Specification<T, TI, DYN> {
        static constexpr TI MAX_ENTITY_SLOTS_PER_INSTANCE = 8;
        static constexpr TI INSTANCES_PER_WORLD = 4;
        static constexpr TI N_CAMERA_AGENTS = 1;
        static constexpr TI MAX_DRONES = 1;
        static constexpr TI CAM_WIDTH = 640;
        static constexpr TI CAM_HEIGHT = 480;
        using SHADING = rl_tools::hyperlux::High;
        static constexpr bool ENABLE_ANTI_ALIASING = false;
        static constexpr TI ANTI_ALIASING_GRID_SIZE = 1;
        static constexpr bool ENABLE_MOTION_BLUR = false;  // exposure is integrated over rendered sub-frames in Python
        static constexpr TI MOTION_BLUR_SAMPLES = 1;
        static constexpr bool SELF_VISIBLE = false;  // like the C++ visual-inertial localization harness
        // the horizontal FOV is drawn per episode from nominal + U(-range, range) degrees;
        // Python sets the nominal through constructor parameters (--fov); the exact value is reported in the episode config
        static constexpr T CAMERA_FOV_RANDOMIZATION_RANGE = 30.0;
        static constexpr T CAMERA_MOUNT_ROTATION_RANDOMIZATION_RANGE = 0;
        static constexpr T CAMERA_MOUNT_OFFSET_RANDOMIZATION_RANGE = 0;
        static constexpr T BRIGHTNESS_RANDOMIZATION_RANGE = 0;  // photometry is handled by the ISP stage
    };
    using BASE_WORLD = hyperdrone::World<SPEC>;

    struct TASK_SPEC: hyperdrone::tasks::visual_inertial_localization::Specification<BASE_WORLD> {
        static constexpr TI FRAME_STRIDE = 1000000;  // render at the IMU rate; frames are subsampled in Python
        static constexpr TI NUM_WAYPOINTS = 200;  // route length (the route cycles when exhausted); scaled with the duration
        static constexpr TI INITIALIZATION_HOLD_STEPS = 0;
        static constexpr T CONNECTION_DISTANCE = 6.0;
        static constexpr T ROADMAP_SPACING = 2.0;
        static constexpr T CRUISE_SPEED_MIN = 0.6;
        static constexpr T CRUISE_SPEED_MAX = 1.6;
        static constexpr T MAX_ACCELERATION = 3.0;
        static constexpr T MAX_JERK = 12.0;
        static constexpr T MAX_YAW_RATE = 0.8;
        static constexpr T PHASE_ACCELERATION = 2.0;
        static constexpr T PHASE_JERK = 6.0;
        static constexpr T TRACKING_MARGIN = 0.5;  // hover before the route starts
    };
    using WORLD = hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>;
}
