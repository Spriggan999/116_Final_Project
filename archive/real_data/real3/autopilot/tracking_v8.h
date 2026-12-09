#include <rl_tools/version.h>
#include <rl_tools/rl_tools.h>
#if (defined(RL_TOOLS_DISABLE_INCLUDE_GUARDS) || !defined(RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_VISUAL_INERTIAL_LOCALIZATION_TRACKING_OPERATIONS_CPU_H)) && (RL_TOOLS_USE_THIS_VERSION == 1)
#pragma once
#define RL_TOOLS_RL_ENVIRONMENTS_HYPERDRONE_TASKS_VISUAL_INERTIAL_LOCALIZATION_TRACKING_OPERATIONS_CPU_H

#include <rl_tools/rl/environments/hyperdrone/tasks/visual_inertial_localization/planning_operations_cpu.h>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <rl_tools/rl/environments/hyperdrone/controllers/raptor/operations_cpu.h>

RL_TOOLS_NAMESPACE_WRAPPER_START
namespace rl_tools {
    // decoupled yaw (learnprior): the yaw target is the travel heading plus an offset: a per-segment random offset
    // (uniform in [-VIOL_YAW_SEG, VIOL_YAW_SEG]) plus a constant spin (VIOL_YAW_SPIN rad/s, sign per flight).
    // VIOL_YAW_SEG = VIOL_YAW_SPIN = 0 is the original nose-first autopilot.
    // real3 v8: every VIOL_* knob is read once from the environment (V8_<NAME>, e.g. V8_WEAVE_XY=0.12), so one compiled
    // simulator serves all motion configurations.
    struct VIOLConfig { double v[14]; };
    inline const VIOLConfig& viol_cfg() {
        static VIOLConfig c = [] { VIOLConfig r; const char* n[14] = {"V8_YAW_SEG", "V8_YAW_SPIN", "V8_YAW_HOLD", "V8_WEAVE_XY", "V8_WEAVE_Z", "V8_WEAVE_FLO", "V8_WEAVE_FHI", "V8_STOP_P", "V8_STOP_LO", "V8_STOP_HI", "V8_PACE_MOD", "V8_YAW_FREE", "V8_YAW_JIT", "V8_VAR"}; const double d[14] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 1.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0};
            for (int i = 0; i < 14; i++) { const char* e = std::getenv(n[i]); r.v[i] = e ? std::atof(e) : d[i]; } return r; }();
        return c;
    }
#undef VIOL_YAW_SEG
#define VIOL_YAW_SEG (viol_cfg().v[0])
#undef VIOL_YAW_SPIN
#define VIOL_YAW_SPIN (viol_cfg().v[1])
#undef VIOL_YAW_HOLD
#define VIOL_YAW_HOLD (viol_cfg().v[2])
#undef VIOL_WEAVE_XY
#define VIOL_WEAVE_XY (viol_cfg().v[3])
#undef VIOL_WEAVE_Z
#define VIOL_WEAVE_Z (viol_cfg().v[4])
#undef VIOL_WEAVE_FLO
#define VIOL_WEAVE_FLO (viol_cfg().v[5])
#undef VIOL_WEAVE_FHI
#define VIOL_WEAVE_FHI (viol_cfg().v[6])
#undef VIOL_STOP_P
#define VIOL_STOP_P (viol_cfg().v[7])
#undef VIOL_STOP_LO
#define VIOL_STOP_LO (viol_cfg().v[8])
#undef VIOL_STOP_HI
#define VIOL_STOP_HI (viol_cfg().v[9])
#undef VIOL_PACE_MOD
#define VIOL_PACE_MOD (viol_cfg().v[10])
#undef VIOL_YAW_FREE
#define VIOL_YAW_FREE (viol_cfg().v[11])
#undef VIOL_YAW_JIT
#define VIOL_YAW_JIT (viol_cfg().v[12])
#undef VIOL_VAR
#define VIOL_VAR (viol_cfg().v[13])   // per-flight spread: weave amplitude and stop probability x U(1 - VAR, 1 + VAR)
    // real3 v8 additions (all default off -> identical to the learnprior autopilot):
    //   VIOL_YAW_HOLD (s): the yaw offset is redrawn on a time grid (hold U(0.5, 1.5) x HOLD s) instead of per waypoint.
    //   VIOL_WEAVE_XY / _Z (m RMS): band-limited (VIOL_WEAVE_FLO..FHI Hz, 6 sinusoids per axis) offset added to the reference
    //     position (and its derivative to the target velocity): the small, continual corrections of a piloted flight.
    //   VIOL_STOP_P: probability per 4 s slot of a stop (pace -> 0 for U(VIOL_STOP_LO, VIOL_STOP_HI) s, then the phase
    //     ramps back); VIOL_PACE_MOD: slow (0.05-0.3 Hz) pace modulation amplitude (stop-and-go / speed changes).
    inline uint32_t viol_hash(uint32_t a, uint32_t b) { uint32_t h = a * 2654435761u ^ (b + 0x9e3779b9u) * 2246822519u; h ^= h >> 15; h *= 2654435761u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16; return h; }
    template <typename T> T viol_u(uint32_t a, uint32_t b) { return (T)(viol_hash(a, b) & 0xffffffu) / (T)16777215; }
    template <typename PARAMS> uint32_t viol_flight(const PARAMS& parameters) {
        auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
        return viol_hash(bits((float)parameters.waypoints[0][0]), bits((float)parameters.waypoints[0][1]) ^ bits((float)parameters.waypoints[0][2]));
    }
    // weave offset (pos) and its time derivative (vel) at time t; ramps in over the first 2 s
    template <typename T, typename PARAMS> void viol_weave(const PARAMS& parameters, T t, T* pos, T* vel) {
        for (int a = 0; a < 3; a++) { pos[a] = 0; vel[a] = 0; }
        if (VIOL_WEAVE_XY == 0.0 && VIOL_WEAVE_Z == 0.0) return;
        const uint32_t g = viol_flight(parameters); const T ramp = t < (T)2 ? t / (T)2 : (T)1;
        for (int a = 0; a < 3; a++) {
            const T amp = (T)(a < 2 ? VIOL_WEAVE_XY : VIOL_WEAVE_Z) * (T)0.57735 * ramp * ((T)1 + (T)VIOL_VAR * ((T)2 * viol_u<T>(g, 50) - (T)1));   // 6 unit sinusoids: RMS sqrt(3)
            for (int k = 0; k < 6; k++) {
                const T f = (T)VIOL_WEAVE_FLO + ((T)VIOL_WEAVE_FHI - (T)VIOL_WEAVE_FLO) * viol_u<T>(g, 100 + a * 16 + k);
                const T ph = (T)6.283185307 * viol_u<T>(g, 200 + a * 16 + k); const T w = (T)6.283185307 * f;
                pos[a] += amp * std::sin(w * t + ph); vel[a] += amp * w * std::cos(w * t + ph);
            }
        }
    }
    // pace factor: slow modulation x stops
    template <typename T, typename PARAMS> T viol_pace(const PARAMS& parameters, T t) {
        if (VIOL_STOP_P == 0.0 && VIOL_PACE_MOD == 0.0) return (T)1;
        const uint32_t g = viol_flight(parameters); T m = 1;
        if (VIOL_PACE_MOD > 0.0) {
            T s = 0; for (int k = 0; k < 3; k++) { const T f = (T)0.05 + (T)0.25 * viol_u<T>(g, 300 + k); s += std::sin((T)6.283185307 * f * t + (T)6.283185307 * viol_u<T>(g, 310 + k)); }
            m = (T)1 + (T)VIOL_PACE_MOD * s * (T)0.57735; if (m < (T)0.1) m = (T)0.1;
        }
        if (VIOL_STOP_P > 0.0 && t > (T)3) {
            const long slot = (long)(t / (T)4);
            for (long sl = slot - 1; sl <= slot; sl++) {
                if (sl < 0 || viol_u<T>(g, 1000 + (uint32_t)sl) >= (T)VIOL_STOP_P * ((T)1 + (T)VIOL_VAR * ((T)2 * viol_u<T>(g, 51) - (T)1))) continue;
                const T t0 = (T)4 * (T)sl + (T)4 * viol_u<T>(g, 2000 + (uint32_t)sl);
                const T d = (T)VIOL_STOP_LO + ((T)VIOL_STOP_HI - (T)VIOL_STOP_LO) * viol_u<T>(g, 3000 + (uint32_t)sl);
                if (t >= t0 && t < t0 + d) m = 0;
            }
        }
        return m;
    }
    // free-look yaw (V8_YAW_FREE=1): the yaw target ignores the travel direction: a random walk of steps U(-SEG, SEG) on the
    // hold grid (as YAW_HOLD) from a per-flight start angle, plus a small jitter (V8_YAW_JIT rad, 0.15-0.6 Hz).
    template <typename T, typename PARAMS> T viol_free_yaw(const PARAMS& parameters, T t) {
        const uint32_t g = viol_flight(parameters); T y = (T)6.283185307 * viol_u<T>(g, 7000), t0 = 0; uint32_t i = 0;
        const T hold = VIOL_YAW_HOLD > 0.0 ? (T)VIOL_YAW_HOLD : (T)10;
        while (i < 100000) { const T h = hold * ((T)0.5 + viol_u<T>(g, 5000 + i)); if (t < t0 + h) break; t0 += h; i++; y += (T)VIOL_YAW_SEG * ((T)2 * viol_u<T>(g, 6000 + i) - (T)1); }
        for (int k = 0; k < 3; k++) { const T f = (T)0.15 + (T)0.45 * viol_u<T>(g, 7100 + k); y += (T)VIOL_YAW_JIT * (T)0.57735 * std::sin((T)6.283185307 * f * t + (T)6.283185307 * viol_u<T>(g, 7200 + k)); }
        return y;
    }
    template <typename T, typename PARAMS>
    T viol_yaw_offset(const PARAMS& parameters, unsigned long waypoint, unsigned long task_step, T dt) {
        if (VIOL_YAW_SEG == 0.0 && VIOL_YAW_SPIN == 0.0) return (T)0;
        if (VIOL_YAW_HOLD > 0.0) {   // time grid: hold lengths U(0.5, 1.5) x HOLD, offset U(-SEG, SEG) per hold
            const uint32_t g = viol_flight(parameters); const T t = (T)task_step * dt; T t0 = 0; uint32_t i = 0;
            while (true) { const T h = (T)VIOL_YAW_HOLD * ((T)0.5 + viol_u<T>(g, 5000 + i)); if (t < t0 + h || i > 100000) break; t0 += h; i++; }
            return (T)VIOL_YAW_SEG * ((T)2 * viol_u<T>(g, 6000 + i) - (T)1) + (T)VIOL_YAW_SPIN * (T)task_step * dt * ((g & 1u) ? (T)1 : (T)-1);
        }
        auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
        uint32_t h = bits((float)parameters.waypoints[waypoint][0]) * 2654435761u ^ bits((float)parameters.waypoints[waypoint][1]) * 2246822519u;
        h ^= h >> 15; h *= 2654435761u; h ^= h >> 13;
        const T u = (T)(h & 0xffffu) / (T)65535;
        uint32_t g = bits((float)parameters.waypoints[0][0]) * 3266489917u ^ bits((float)parameters.waypoints[0][1]); g ^= g >> 16;
        const T sgn = (g & 1u) ? (T)1 : (T)-1;
        return (T)VIOL_YAW_SEG * ((T)2 * u - (T)1) + sgn * (T)VIOL_YAW_SPIN * (T)task_step * dt;
    }
    template <typename DEVICE, typename TASK_SPEC>
    bool sample_trajectory_reference(DEVICE& device, const rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>& world, const typename rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>::Parameters& parameters, const typename rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>::State& state, rl::environments::hyperdrone::tasks::visual_inertial_localization::trajectory::Sample<typename rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>::TRAJECTORY_SPEC>& sample) {
        using WORLD = rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>;
        sample = {};
        if (!parameters.route_valid || state.collision) {
            for (unsigned axis = 0; axis < 3; axis++) {
                sample.position[axis] = state.position[axis];
            }
            return false;
        }
        if (state.current_waypoint == 0) {
            for (unsigned axis = 0; axis < 3; axis++) {
                sample.position[axis] = parameters.waypoints[0][axis];
            }
            return true;
        }
        rl::environments::hyperdrone::tasks::visual_inertial_localization::trajectory::Segment<typename WORLD::TRAJECTORY_SPEC> segment;
        const bool ok = trajectory_segment(device, world, parameters, state.current_waypoint, segment) && evaluate(device, segment, state.segment_time, sample);
        if (ok && (VIOL_WEAVE_XY != 0.0 || VIOL_WEAVE_Z != 0.0)) {
            using T = typename WORLD::T; T wp[3], wv[3];
            viol_weave<T>(parameters, (T)world.task_step * parameters.agents[0].dynamics.integration.dt, wp, wv);
            for (unsigned axis = 0; axis < 3; axis++) sample.position[axis] += wp[axis];
        }
        return ok;
    }
    template <typename DEVICE, typename TASK_SPEC, typename PARAMETER_SPEC, typename STATE_SPEC, typename RNG>
    void control_trajectory(DEVICE& device, rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>& world, Tensor<PARAMETER_SPEC>& parameters, Tensor<STATE_SPEC>& states, RNG& rng) {
        using WORLD = rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>;
        using T = typename WORLD::T;
        using TI = typename WORLD::TI;
        for (TI instance = 0; instance < WORLD::INSTANCES; instance++) {
            auto& state = get_ref(device, states, instance);
            const auto& instance_parameters = get_ref(device, parameters, instance);
            rl::environments::hyperdrone::tasks::visual_inertial_localization::trajectory::Sample<typename WORLD::TRAJECTORY_SPEC> sample;
            const bool valid = sample_trajectory_reference(device, world, instance_parameters, state, sample);
            rl::environments::hyperdrone::controllers::raptor::Target<T> target;
            for (TI axis = 0; axis < 3; axis++) {
                target.position[axis] = state.position[axis] + math::clamp(device.math, sample.position[axis] - state.position[axis], -TASK_SPEC::TARGET_POSITION_ERROR_CLIP, TASK_SPEC::TARGET_POSITION_ERROR_CLIP);
                target.linear_velocity[axis] = sample.velocity[axis] * state.phase_rate;
            }
            if (valid && state.current_waypoint > 0 && (VIOL_WEAVE_XY != 0.0 || VIOL_WEAVE_Z != 0.0)) {
                T wp[3], wv[3]; viol_weave<T>(instance_parameters, (T)world.task_step * instance_parameters.agents[0].dynamics.integration.dt, wp, wv);
                for (TI axis = 0; axis < 3; axis++) target.linear_velocity[axis] += wv[axis];
            }
            target.yaw = state.target_yaw;
            const T dt = instance_parameters.agents[0].dynamics.integration.dt;
            if (valid && state.current_waypoint > 0) {
                T forward[2] = {sample.velocity[0], sample.velocity[1]};
                if (forward[0] * forward[0] + forward[1] * forward[1] < (T)1e-6) {
                    for (TI axis = 0; axis < 2; axis++) {
                        forward[axis] = instance_parameters.waypoints[state.current_waypoint][axis] - sample.position[axis];
                    }
                }
                if (forward[0] * forward[0] + forward[1] * forward[1] > (T)1e-8) {
                    const T desired_yaw = VIOL_YAW_FREE > 0.0 ? viol_free_yaw<T>(instance_parameters, (T)world.task_step * dt) : math::atan2(device.math, forward[1], forward[0]) + viol_yaw_offset<T>(instance_parameters, state.current_waypoint, world.task_step, dt);
                    const T delta = math::atan2(device.math, math::sin(device.math, desired_yaw - target.yaw), math::cos(device.math, desired_yaw - target.yaw));
                    update_yaw_target(device, world.controller, state, target, delta, dt, TASK_SPEC::MAX_YAW_RATE);
                }
            }
            state.target_yaw = target.yaw;
            observe(device, world.controller, world.controller_state, world.controller_buffer, state, target, instance);
        }
        evaluate_step(device, world.controller, world.controller_state, world.controller_buffer, rng);
    }
    template <typename DEVICE, typename TASK_SPEC, typename RNG>
    void advance_trajectory(DEVICE& device, rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>& world, typename rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>::Parameters& parameters, const typename rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>::State& state, typename rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>::State& next, RNG& rng) {
        using WORLD = rl::environments::hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>;
        using T = typename WORLD::T;
        using TI = typename WORLD::TI;
        next.current_waypoint = state.current_waypoint;
        next.segment_time = state.segment_time;
        next.target_yaw = state.target_yaw;
        next.phase_rate = state.phase_rate;
        next.phase_acceleration = state.phase_acceleration;
        next.completed_routes = state.completed_routes;
        next.collision = state.collision;
        T from[3], to[3];
        trajectory_scene_position(device, parameters, state.position, from);
        trajectory_scene_position(device, parameters, next.position, to);
        bool finite = true;
        for (TI axis = 0; axis < 3; axis++) {
            finite = finite && finite_trajectory_value(device, next.linear_velocity[axis]) && finite_trajectory_value(device, next.angular_velocity[axis]);
        }
        for (TI axis = 0; axis < 4; axis++) {
            finite = finite && finite_trajectory_value(device, next.orientation[axis]);
        }
        if (state.collision || !parameters.route_valid || !finite || !collision_free(device, world.navigation[world.active_slot].geometry, from, to, TASK_SPEC::COLLISION_RADIUS + (T)0.0001)) {
            next = state;
            next.collision = true;
            return;
        }
        if constexpr (TASK_SPEC::NUM_WAYPOINTS == 1) {
            return;
        }
        if (world.task_step <= TASK_SPEC::INITIALIZATION_HOLD_STEPS) {
            return;
        }
        if (next.current_waypoint == 0) {
            next.current_waypoint = 1;
        }
        const T dt = parameters.agents[0].dynamics.integration.dt;
        rl::environments::hyperdrone::tasks::visual_inertial_localization::trajectory::Sample<typename WORLD::TRAJECTORY_SPEC> sample;
        if (!sample_trajectory_reference(device, world, parameters, next, sample)) {
            next.collision = true;
            return;
        }
        const T error = trajectory_distance(device, sample.position, next.position);
        T pace = math::clamp(device.math, ((T)0.9 * TASK_SPEC::TRACKING_MARGIN - error) / ((T)0.4 * TASK_SPEC::TRACKING_MARGIN), (T)0, (T)1);
        T forward[2] = {sample.velocity[0], sample.velocity[1]};
        if (forward[0] * forward[0] + forward[1] * forward[1] < (T)1e-6) {
            for (TI axis = 0; axis < 2; axis++) {
                forward[axis] = parameters.waypoints[next.current_waypoint][axis] - sample.position[axis];
            }
        }
        if (forward[0] * forward[0] + forward[1] * forward[1] > (T)1e-8) {
            const auto& q = next.orientation;
            const T yaw = math::atan2(device.math, (T)2 * (q[0] * q[3] + q[1] * q[2]), (T)1 - (T)2 * (q[2] * q[2] + q[3] * q[3]));
            const T heading = math::atan2(device.math, forward[1], forward[0]) + viol_yaw_offset<T>(parameters, next.current_waypoint, world.task_step, dt);
            const T alignment = math::max(device.math, (T)0, math::cos(device.math, heading - yaw));
            if (VIOL_YAW_FREE == 0.0) pace *= alignment * alignment;   // free-look: a multirotor flies in any direction
        }
        pace *= viol_pace<T>(parameters, (T)world.task_step * dt);
        rl::environments::hyperdrone::tasks::visual_inertial_localization::trajectory::Phase<typename WORLD::TRAJECTORY_SPEC> phase{next.phase_rate, next.phase_acceleration};
        const T phase_acceleration = math::min(device.math, TASK_SPEC::PHASE_ACCELERATION, math::min(device.math, (T)0.35 * TASK_SPEC::MAX_ACCELERATION / TASK_SPEC::CRUISE_SPEED_MAX, (T)0.25 * TASK_SPEC::MAX_JERK / ((T)3 * (T)0.65 * TASK_SPEC::MAX_ACCELERATION)));
        const T phase_jerk = math::min(device.math, TASK_SPEC::PHASE_JERK, (T)0.25 * TASK_SPEC::MAX_JERK / TASK_SPEC::CRUISE_SPEED_MAX);
        next.segment_time += advance(device, phase, pace, dt, phase_acceleration, phase_jerk);
        next.phase_rate = phase.rate;
        next.phase_acceleration = phase.acceleration;
        if (next.segment_time >= parameters.durations[next.current_waypoint]) {
            next.segment_time -= parameters.durations[next.current_waypoint];
            if (next.current_waypoint + 1 < TASK_SPEC::NUM_WAYPOINTS) {
                next.current_waypoint++;
            } else {
                next.completed_routes++;
                next.collision = !sample_trajectory(device, world, parameters, next, rng, false);
            }
        }
    }
}
RL_TOOLS_NAMESPACE_WRAPPER_END
#endif
