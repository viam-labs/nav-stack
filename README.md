# nav-stack

A Viam navigation stack for mapping, localization, and obstacle-aware navigation
on any Viam base.

This module (`viam-labs:nav-stack`) provides:

| Model | API | Purpose |
| --- | --- | --- |
| `viam-labs:nav-stack:slam` | `rdk:service:slam` | Builtin occupancy mapping + localization. |
| `viam-labs:nav-stack:navigation` | `rdk:service:navigation` | Locations, routes, zones, planned navigation, and direct go-to. |
| `viam-labs:nav-stack:navigation-external` | `rdk:service:navigation` | Same Navigation service against **any** `rdk:service:slam`. |
| `viam-labs:nav-stack:nav-camera` | `rdk:component:camera` | Renders costmap + plan(s), pose, footprint and goal as a live camera image. |
| `viam-labs:nav-stack:sim-base` | `rdk:component:base` | Simulated base for hardware-free mapping / nav (`SetVelocity` → raycast world). |
| `viam-labs:nav-stack:explore` | `rdk:service:generic` | Autonomous mapping drive: goes to the edges of the map until nothing reachable is unexplored, then saves the map and returns home. |
| `viam-labs:nav-stack:explore-view` | `rdk:component:camera` | The `nav-camera` image with the explore run's status on top: phase, time, area mapped, goals, frontiers left. |
| `viam-labs:nav-stack:rplidar` / `wit-imu` / `shm-pointcloud` | camera / movement_sensor | Optional sensor helpers with POSIX shm for low-latency reads. |

## How it works

SLAM and navigation run in the module over Viam APIs (lidar point clouds / shm,
movement sensor, `Base.SetVelocity`). No external navigation stack install is
required.

SLAM's engine (matching, painting the map, loop closure, repairs) runs in a
process of its own, started by the module. Its work is heavy and, in the
module's process, held Python's interpreter lock against navigation's control
loop and the Viam API: replaying a 3D-lidar load, navigation's control step,
usually under 10 ms, took up to 0.37 s, and up to 0.08 s with SLAM in its own
process (`tools/bench_nav_latency.py`). The module still reads the sensors and sends
the scans and odometry over; navigation's pose is SLAM's last pose plus the
odometry read since, worked out in the module, so it never waits on SLAM. If
SLAM's process dies, the module starts it again on the same map. The
simulator keeps SLAM in the module.

nav-stack's hottest loops are written in C (`src/native/`) and called through
ctypes. In SLAM: painting each lidar beam into the map, loop closure's
correlative search, scan-match scoring, and map health's doubled-wall check.
In navigation: the footprint guard's collision geometry. Each replaced NumPy
or Python code and gives the same results to the last bit. Viam's cloud build
compiles them into one library in each platform's package (`linux/amd64`,
`linux/arm64`, `darwin/arm64`). The module does not start without it. From a
checkout, run `src/native/build.sh` once, and again after changing the C; the
tests and `scripts/run_local_sim.sh` build it themselves. Any compiler works,
as long as it builds with `-ffp-contract=off`.

```mermaid
flowchart LR
  lidar["Viam lidar(s)"] --> slam["builtin SLAM"]
  odom["Viam movement sensor"] --> slam
  slam -->|"map + pose"| nav["builtin nav"]
  lidar --> nav
  nav -->|"SetVelocity"| base["Viam base"]
```

## Prerequisites

- A host running `viam-server` (Linux is typical; macOS can run the builtin path
  where serial/shm allow). The OS Python does not matter: on first deploy,
  `setup.sh` installs [uv](https://docs.astral.sh/uv/) and Python 3.12 under
  `~/.viam/nav-stack/uv`, creates the venv, and installs the requirements. This
  needs internet access to astral.sh, github.com and PyPI. If uv cannot be
  fetched, setup uses the system `python3` instead, which must be 3.10 or newer;
  `NAV_STACK_USE_UV=0` forces that path.

## Configuration

### SLAM service

```json
{
  "name": "slam",
  "api": "rdk:service:slam",
  "model": "viam-labs:nav-stack:slam",
  "attributes": {
    "base": "my-base",
    "movement_sensor": "odometry",
    "lidars": [
      { "name": "front-lidar", "mount": { "x": 0.2, "y": 0.0, "theta": 0.0 } },
      { "name": "rear-lidar",  "mount": { "x": -0.2, "y": 0.0, "theta": 3.14159 } }
    ],
    "mode": "mapping",
    "maps_dir": "/root/.viam/nav-stack/maps",
    "active_map": "ground-floor"
  }
}
```

A single lidar can be given as `"lidar": "front-lidar"`.

Per-lidar options include mount pose, `scan_source` (`auto` / `get_laser_scan` /
`point_cloud`), height band (`z_min` / `z_max`), and `obstacles_only` (when
`true`, the sensor is used only for obstacle avoidance — not SLAM matching or
mapping). When `mount` is omitted, the module fills it from the Viam
framesystem (component → `base`), converting Viam's Y-forward base axes into
nav-stack's X-forward mounts so scans align with odom. Explicit `mount`
still wins. A failed frame-system read (for example "Connection lost" while a
frame change rebuilds the base and SLAM together) is retried for about 15 s,
with scans held, before SLAM falls back to the config mounts. SLAM `get_status`
reports the outcome as `framesystem_mounts` (`state`: `resolving`, `retrying`, `resolved`,
`fallback` or `not_needed`, with `attempts` and the last `error`). It also
gives each lidar SLAM reads a `coverage`: the arc its returns have come from,
about its mount, measured from the scans themselves (`center_deg`: 0 is
straight ahead, positive to the left; `width_deg`: 360 is all round; `scans`:
how many were counted). A viewer can then draw a lidar that looks one way as
what it is: the dome lidar on an AgiBot D2 Max reads as the 180° ahead of it,
where the mount alone does not say which way it sees. `coverage` is `null`
for the first 30 scans, and an all-round lidar that has only ever faced open
space beyond its range on one side reads narrower until something there
comes into range. Example depth camera for avoidance only:

```json
{
  "name": "depth-cam",
  "scan_source": "point_cloud",
  "obstacles_only": true,
  "cloud_frame": "camera_optical",
  "shm_name": "",
  "max_range": 4.0,
  "min_range": 0.4,
  "z_min": 0.15,
  "z_max": 1.5,
  "mount": { "x": 0.15, "y": 0.0, "z": 0.4, "theta": 0.0 }
}
```

RealSense / OpenCV depth clouds use **optical** axes (Z forward). Set
``cloud_frame: "camera_optical"`` so depth is remapped to X-forward before the
mount and height band; without it, depth collapses into Z and paints a blob on
the robot in the local costmap. Refresh rate is nav-side
``obstacles_only_rate_hz`` (default `5`); set a POSIX ``shm_name`` (or use
``shm-pointcloud``) before pushing toward 10–20 Hz.

Obstacles an `obstacles_only` camera saw are remembered (within 1.2 m, up to
20 s) after they leave its horizontal view, e.g. the low part of a curved table
leg beside the robot that the lidar plane misses. A point is forgotten when a
newer frame looks at it and sees nothing, or when the body covers it. Set the
camera's horizontal field of view with ``fov_deg`` (default `87`, RealSense
D4xx depth).

`avoid_obstacles_above_cart` (default `true`) remembers those same depth
returns out to 2.5 m after they leave the *vertical* view (`vfov_deg`, default
`58`). A later frame that still points at that spot but can no longer see that
height does not clear them, so the cart does not drive underneath. By default
the band is whatever the depth camera already reports, up to its ``z_max``.
Set ``cart_height_m`` only to ignore returns at or below the top of the cart.

Point-cloud returns whose base-frame XY lies inside the robot's box are
dropped (`crop_inside_footprint`, default on once a footprint is known). That
removes a stand or mast on the chassis without a radial `min_range`, so a hit
the same distance in front of the bumper is kept. Set
`"crop_inside_footprint": false` to keep those returns.

Each `GetPointCloud` for a lidar also asks its driver for just those points
(`crop_in_driver`, default `true`): `extra.crop` carries the lidar's
`z_min`/`z_max`, `min_range`/`max_range`, its `mount`, and the robot's box or
radius when the footprint crop is on. A driver that knows it (such as
`viam:agibot:g2-lidar`) sends only the points nav-stack would keep, unchanged
and in its own frame; on G2-Genie that halved each 234 KB Livox scan before
dropping the robot itself. A driver that does not know it ignores it, and one
that fails a read carrying it is read whole from then on. Depth cameras
(`cloud_frame: camera_optical`) are never asked. Set `"crop_in_driver": false`
to always read whole clouds.

**Footprint resolution** (SLAM, `navigation` and `navigation-external` alike):
the base's framesystem box geometry is read as Viam +Y forward (length), +X
right (width). `footprint_length_m` and `footprint_width_m` are optional and
each overrides its own side of that box, so setting only one keeps the other
from the framesystem. A side neither sets takes `2 × robot_radius` when the
other side is known. With no box and no `footprint_*`, navigation stays on its
circular `robot_radius` model and SLAM crops a `robot_radius` disc. `0` and
`null` mean "not set". Nav's `robot_radius` defaults to the box's half-width.

**The rest of the robot** (`robot_body`, SLAM and `navigation`, default on):
everything that hangs from the base in the machine's frame system and has a
shape is part of the robot. That covers arms, grippers, a torso or head, cameras with a
geometry, a mast or tray. Arms, gantries and grippers are posed from their
joints, read 5 times a second (`get_joint_positions`, `get_position`,
`get_current_inputs`), through the kinematic models viam-server reports for
them, so a URDF or SVA arm works as configured. Frames that hang from
`world` without going through the base are not part of the robot. The body
comes from the [robot-body](https://github.com/viam-labs/robot-body) library,
shared with other modules (avoidance-base).

- Lidar and depth returns that land on those shapes (within
  `filter_margin_m`, default 0.04 m) are the robot seeing itself and are
  dropped for SLAM and navigation alike: an arm held out in front no longer
  reads as a wall at the bumper.
- What reaches past the base is part of the robot for the collision guard:
  one rectangle per arm (with what is mounted on it) or attachment, swept
  with the base when it drives and turns. The robot stops before the gripper
  meets a wall or a person, and does not turn an outstretched arm through
  one. Something under an arm may be backed away from but not driven deeper
  under, and the base may not reach it.
- Planning keeps the base's center farther from walls by however far the
  body reaches past the base to either side; recovery turns allow for the
  arms' sweep; a recovery reverse needs the whole body clear.

```json
"robot_body": {"rate_hz": 5, "filter_margin_m": 0.04, "exclude": ["camera-wrist"]}
```

Slack cords and cables hanging off an arm are taken for the robot too: a
cluster of at most `cord_max_points` (4) returns, no more than
`cord_max_size_m` (0.04 m) across, within `cord_reach_m` (0.15 m) of a part.
A chair's back, a person or a wall that close returns dozens of points and is
kept. `cord_max_points: 0` turns it off.

`exclude` names frames whose shapes should not count (a geometry that is
wrong). `"robot_body": false` turns it off. SLAM `get_status` reports it
under `robot_body`: the frames, which are read, each part's reach, and how
far its posed arms are from viam-server's own poses (`pose_check`).
Height is not used yet: an arm held high over a low table counts as if it
were at the table's height.

**Tuning via Viam config (no YAML editing required):**

| Attribute | Service | Description |
| --- | --- | --- |
| `mode` | SLAM | `mapping` or `localizing` — selects builtin SLAM node and sets its mode |
| `global_localize_on_start` | SLAM | When `true` in `localizing` mode, run `global_localize` automatically after startup (default `true`) |
| `global_localize_on_start_delay_s` | SLAM | Delay before startup auto-localize (default `4.0`) |
| `global_localize_on_start_options` | SLAM | Optional args merged into startup `global_localize` command; defaults prefer robust boot localization (`full_map: true`, `map_source: live`, finer coarse grid / stronger ray weight) |
| `periodic_relocalize` | SLAM | Background scan-to-map watchdog while localizing (default `false`) |
| `periodic_relocalize_during_navigation` | SLAM | Allow periodic relocalize while MoveOnMap is active (default `false`; soft-holds during nav were disruptive) |
| `localize_mid_nav_apply_max_m` / `_deg` | SLAM | While a goal is active, never apply a pose jump past this size (default `1.0` m / `30°`) — even with `apply: true`. Matches the nav refine force-apply cap; larger mid-drive snaps stay `refused_large` |
| `localize_stopped_recovery_max_m` / `_deg` / `_min_score` | SLAM | After nav stops for bad loc, one recovery may apply a *trusted* match up to `3.0` m / `90°` (score ≥ `0.45`) so the goal can continue instead of stop/go. Weak / ambiguous peaks stay refused |
| `global_localize_on_start_refine` | SLAM | Run a second auto `global_localize` pass after startup (default `true`) |
| `global_localize_on_start_refine_delay_s` | SLAM | Delay before second refine pass (default `8.0`) |
| `global_localize_on_start_refine_max_passes` | SLAM | Max startup refine passes while quality is below target (default `3`) |
| `global_localize_on_start_target_score` | SLAM | Stop refining once score reaches this threshold (default `0.7`) |
| `global_localize_on_start_target_ray_mae_m` | SLAM | Stop refining once ray MAE is at or below this threshold (default `0.4`) |
| `global_localize_on_start_post_apply_refine` | SLAM | Run one delayed post-apply `global_localize` pass (manual-equivalent) after startup (default `true`) |
| `global_localize_on_start_post_apply_refine_delay_s` | SLAM | Delay before post-apply refine pass (default `8.0`) |
| `global_localize_on_start_post_apply_refine_options` | SLAM | Optional args for post-apply refine (default `{ \"map_source\": \"live\" }`) |
| `global_localize_on_start_refine_options` | SLAM | Optional args for refine passes; defaults to local refinement (`full_map: false`, `map_source: live`, `local_yaw_window_deg: 120`, `search_radius_m: 6`) |
| `map_when_still` | SLAM | When `true` (point-cloud lidars only), publish `/scan` once per full stop after dwell, then only if still still after the lidar capture (motion during read aborts). Livox frames densify while stopped. Matcher uses gyro yaw prior with `coarse_search_angle_offset` ≈ ±30°; loop closure stays near stock (`loop_match_minimum_chain_size` 10, `loop_search_maximum_distance` 5 m, fine response ≥ 0.45) to avoid false corridor snaps. Default `false` |
| `map_when_still_dwell_s` | SLAM | Seconds fully stopped before a scan may publish (default `1.0`) |
| `map_when_still_yaw_step_deg` | SLAM | Extra mid-pivot scans every N degrees after dwell (default `0` = full-stop only; set e.g. `15` only if you pause briefly while turning) |
| `map_when_still_max_drift_m` / `_deg` | SLAM | Abort dwell if pose creeps while “still” (defaults `0.03` m / `1.5°`) |
| `wall_yaw_correction` | SLAM | Soft-correct odom yaw from a long side wall in each pause scan (anti-banana). Default `true` when `map_when_still` + point-cloud lidars |
| `wall_yaw_min_length_m` / `wall_yaw_max_step_deg` / `wall_yaw_blend` | SLAM | Wall fit length gate (default `2.0` m), max yaw step per pause (default `2°`), and blend toward the wall (default `0.5`) |
| `mapping_revisit_check` | SLAM | Mapping-time revisit watchdog: periodically scan-match against the live map near the current pose and shift the odom TF when a strong match disagrees, so a revisited corridor links up instead of duplicating. Default `true` when `map_when_still` + point-cloud lidars |
| `mapping_revisit_interval_s` / `_search_radius_m` / `_wide_radius_m` | SLAM | Check interval (default `20` s) and tiered search radii: local first (default `5` m), wider on weak match (default `12` m) |
| `mapping_revisit_min_score` / `_max_ray_mae_m` / `_full_map_min_score` | SLAM | Match quality gates (defaults `0.6` / `0.8` m). The full-map fallback is off (`mapping_revisit_full_map_fallback`); if enabled it needs the stricter `0.75` score since self-similar offices produce convincing wrong corridors |
| `mapping_revisit_min_shift_m` / `_min_shift_deg` / `_max_shift_m` | SLAM | Correct only when the match moved at least `1.0` m / `10°` from the current pose and no more than `10` m (larger = likely false match) |
| `builtin_loop_closure` | SLAM | Builtin automatic loop closure while mapping. Keyframes (every `builtin_loop_node_spacing_m` `0.5` m / `_deg` `20°`) form a pose graph; each new keyframe's last ~2 m of scans is matched against a submap rendered from **older keyframes only** (≥ `builtin_loop_min_travel_m` `6` m of path behind), so the drifted copy being painted now cannot confirm itself. Two consecutive agreeing matches add loop edges, the graph is optimized (error spread along the loop, not dumped on the last pose), and the grid is re-rendered from the corrected keyframes — removing doubled walls. The render runs off the pose lock; scans stored while it runs are drawn onto the result, and the robot's motion meanwhile stays in the pose. It starts from where the last render stood 128 keyframes before the newest when no earlier keyframe moved, so a typical rebuild draws a hundred-odd keyframes however large the map is (a loop that reaches farther back draws them all). Revisit-watchdog corrections and `optimize_pose_graph` use the same graph. Status: `slam_diagnostics.loop_closure`. Default `true` |
| `builtin_loop_search_radius_m` / `_search_window_m` / `_search_window_deg` / `_min_score` | SLAM | Loop detection: correlative search ±`8` m / ±`45°` around the current estimate, accept fit ≥ `0.55`. A long loop can use that whole window; translation larger than ~10% of the distance driven since the old place is still refused. Matches at the window edge or ambiguous in both axes are rejected; along a featureless corridor only the sideways correction carries weight |
| `builtin_loop_check_interval_s` / `_scans_per_node` / `_max_window_nodes` / `builtin_mapping_keyframe_max` | SLAM | Detection at most every `2` s; scans kept per keyframe for re-rendering (`2`); newest keyframes moved per optimization (`900`); keyframes per mapping session (`2000`, ~1 km — past that loop closure stops for the session but the map is kept) |
| `builtin_save_keyframes` | SLAM | `save_map` also writes the keyframe pose graph (`keyframes.npz`: node poses, kept scans, edges, obstacle edits) tied to that `map.pgm` by hash. `start_mapping` on the map reloads them as graph nodes that live loop closure / revisit anchor to but do not move; `repair_map` can re-solve them. Ignored if `map.pgm` changed without it (older maps resume on the flat image as before). Default `true` |
| `map_health_auto_heal` / `map_health_auto_clear` | SLAM | Mid-session heal while builtin mapping: track the top ghost hotspot, tighten revisit, and auto `clear_region` when a **mature** map stays `degrading` near the robot for `map_health_hotspot_persist_n` time-spaced samples (≥40 keyframes, within 6 m). Immature maps stay `cold` (no hotspots). Fresh maps snapshot an ok checkpoint and score only walls added since then (`scope=since_ok`) so re-driving known territory does not look like tearing. It clears only for doubled walls (≥35% of new wall cells), never for wall-angle scatter alone, which a floor with non-parallel walls has anyway. With lidars at more than one height each height is scored by itself and the scores are averaged (`map_health.rule` = `per_height`, one row per 25 cm slice in `heights`): fused, a wall at one height and a shelf 20–55 cm in front of it at another look like a wall drawn twice, and on a robot with lidars at 0.21 m and 1.2 m that alone wiped two 5 m squares of good map in one session. A resumed map is judged the same way: `save_map` writes each height's grid (`height_bands.npz`, tied to that `map.pgm` by hash), `start_mapping` paints on in them, and the map is trusted unless 35% of its walls look doubled one height at a time (`map_health.baseline.rule` = `per_height`). Judged collapsed, a two-Livox robot's map scored 40% doubled against 23% per height, came back from a restart untrusted and extend-only, and kept every stray speck. A map saved without height grids that looks torn collapsed is judged by the heights its saved keyframes drew (`per_height_keyframes`) when those keyframes drew the whole map. Defaults on for builtin mapping. Set `map_health_auto_clear: false` to track only. Status: `slam_diagnostics.hotspot_heal` |
| `map_health_hotspot_persist_n` / `_match_m` / `map_health_auto_clear_pad_m` / `_cooldown_s` / `_min_keyframes` / `_near_m` | SLAM | Persist gate (`6`, ≥5 s apart), match radius (`3` m), clear AABB half-size (`2.5` m), cooldown (`90` s), min keyframes before clear (`40`), max distance from robot to hotspot (`6` m) |
| `builtin_repair_on_save` / `builtin_repair_max_s` | SLAM | After `save_map` while mapping, run map repair in the background (`repair_status`) and apply it only when the map was torn (health `watch`/`degrading`), every correction was confirmed by ≥3 consecutive agreeing keyframes and fit the graph, ghost walls drop by ≥25%, and wall angles / health did not get worse. Applying backs up the previous files to `pre_repair/` (`undo_repair`) and re-saves. Time budget `600` s. Default `true` |
| `builtin_repair_switch_wait_s` | SLAM | `start_localizing` / `start_mapping` on the map a repair is still working on waits up to this long (default `120` s) for it to finish, then loads the repaired files; past that the repair is cancelled, and it is cancelled at once when its own pace shows it cannot finish in that time (a repair of a large map takes minutes). Switching to another map cancels it right away |
| `mapping_revisit_slice_verify` | SLAM | Multi-height-slice veto for revisit corrections (3D lidar only). The 2D map holds one z-band silhouette and desk clutter is self-similar in it; this records sparse per-band grids (knee + head height by default) from trusted pause scans and rejects a proposed correction whose pose disagrees with any band that has reference data there. Default `true` |
| `mapping_revisit_slice_bands` / `_slice_min_hit_rate` / `_slice_resolution_m` | SLAM | Extra height bands as `[z_min, z_max]` pairs in meters (default `[[0.15, 0.45], [1.6, 2.4]]`), per-band hit-rate gate (default `0.4`), and grid cell size (default `0.15` m) |
| `mapping_revisit_keyframes` | SLAM | Store a pause keyframe (2D endpoints + height slices + map pose) on every accepted `map_when_still` `/scan` publish, and match against those views when occupancy revisit scores are weak — helps when you stop at different places/angles than the first visit. Default `true` |
| `mapping_revisit_keyframe_min_spacing_m` / `_deg` / `_max` / `_match_tol_m` / `_min_score` | SLAM | Keyframe dedupe spacing (default `0.5` m / `20°`), max stored frames (`250`), NN match tolerance (`0.3` m), and accept threshold (`0.55` hit-rate) |
| `movement_sensor_yaw_deg` | SLAM | Yaw (degrees) of the movement sensor's +x axis relative to robot forward. Wit silk-screen Y forward with reverse +Y accel usually needs `90`; geometric Y-forward with correct-signed +Y needs `-90`. Pick the sign that makes forward drive produce positive robot-X velocity (default `0`) |
| `map_pose_yaw_offset_deg` | SLAM | Added to `GetPosition` yaw only (App arrow vs map). Prefer lidar `mount.theta` — park facing a wall and check status `nearest_return_bearing_deg` / `suggested_mount_theta_deg`. Cosmetics (±45) do not fix ghost walls (default `0`) |
| `heading_sensor_yaw_deg` | SLAM | Same mount-yaw correction for the dedicated `heading_sensor` (default `0`) |
| `gyro_still_threshold_dps` | `wit-imu` | Gyro "still" threshold (register `0x61`) sent on every start, not saved to flash. The factory `0` lets the firmware auto-zero any steady turn: a smooth 5°/s turn lost >90% of its yaw on tracer2a, so nav's gentle steering corrections walked the heading off. `0.05` tracks slow turns within ~0.5% with no drift at rest. `null` leaves the device setting alone (default `0.05`) |
| lidar `mount.pitch`, `mount.roll` | SLAM | Mount tilt in radians (positive pitch = forward axis tilted down). Levels the cloud before z filtering — even a ~2° mast tilt pulls floor returns into the z band at 15–20 m and imprints phantom borders at max range (default `0`) |
| `base_velocity_convention` | SLAM | `viam` (default, Y-forward) or `x_forward` (X-forward); legacy `mir` accepted as alias for `viam` — maps builtin nav `cmd_vel` to Viam base `SetVelocity` axes |
| `lean_sensor` | SLAM | A movement sensor whose accelerometer and gyro give the lean that `level_3d_clouds` levels by, instead of `movement_sensor`'s orientation: use the IMU on the 3D lidar's own body when the odometry's orientation is another body's. Gravity's direction is tracked with the gyro and pulled toward the accelerometer over about a second, so a step does not tip it. Its axes come from the frame system (`lean_sensor_mount`, `{"theta", "pitch", "roll"}` in radians in base_link, overrides); one framed on a SLAM lidar is placed through that lidar's mount as configured, so an error in the mount's pitch or roll cancels. On an AgiBot X2 the torso IMU, which its leg odometry also reports, read a 3.1° lean while the floor in the chest lidar's cloud was tilted 4.8° and the lidar's own IMU read 4.85°: leveled by the torso, the floor 4-8 m ahead sat at 0.19 m, inside the mapping band; by the lidar's IMU (`"lean_sensor": "imu-lidar"`), at 0.05 m. While it is set and fails to read, nothing is leveled. The status's `lean` shows the source, roll, pitch and whether clouds are being leveled |
| `lidar_capture_stamps` | SLAM | `true` (default): SLAM asks each lidar it reads over gRPC for when the cloud was measured (`GetPointCloud` `extra` `{"stamp": true}`), and a driver that knows it (`viam:agibot:x2-lidar`) begins the PCD with `# stamp_ns <n>`, its first point's time; with the cloud's `time` field the scan is timed at the middle of its sweep. A polled scan is otherwise timed when it is read, up to a scan period plus the sweep after it was measured: on an AgiBot X2 recording that put the scans about 0.1 s late against odometry, and correcting it took SLAM's median position error from 2.7-7 m to 0.5-0.8 m. A stamp is used only when it makes the scan 0-0.5 s old as it arrives (the two clocks must agree); otherwise, and for drivers without stamps, the read time stands. The status's `lidars[].capture_stamp` shows the ages seen (expect about 50-150 ms for a 10 Hz lidar). `false`: nothing is asked |
| `record` / `record_dir` | SLAM | Record what builtin SLAM reads, to replay the drive later: each lidar's clouds as the driver sent them (with when each was asked for, arrived and was measured), every odometry reading with the lean SLAM levels by, the `lean_sensor`'s raw readings, which scans the engine took, and SLAM's pose each time it moved. `record`: `false` (default) records nothing; `true` records whenever SLAM runs, restarts included. The `record_start` and `record_stop` DoCommands turn recording on or off at once, until the module restarts: then `record` decides again. A config change keeps what they chose, so changing a setting mid-drive does not end a recording, unless `record` itself changes. Each recording is a new folder, named for its start time in UTC, under `record_dir` (default: `recordings` beside `maps_dir`, so `/root/.viam/nav-stack/recordings`). A writer thread does the writing, so SLAM is never held up; if the writer falls behind, readings are dropped and counted. `get_status` `recording` (and each DoCommand's answer) shows whether it is recording (`active`), the folder, the bytes written, what was recorded and dropped, and why it stopped; after a recording ends, the last one. An AgiBot X2's lidar (about 25,000 points, 10 Hz) takes about 5 MB a second, 18 GB an hour. `tools/navstack_recording.py` turns a folder into a run for the replay harness (see Offline evaluation) |
| `record_max_gb` / `record_min_free_gb` | SLAM | Recording stops by itself, and says so in the log and in `recording.stopped`, once its folder reaches `record_max_gb` (default `20`) or the disk has less than `record_min_free_gb` free (default `5`) |
| `heading_recover_max_deg` | SLAM | How far either side of the odometry heading mapping may turn the pose when a scan stops matching the map and SLAM searches for a heading that fits (default `180`: the whole circle, for wheel yaw that can be tens of degrees off after a spin). Lower it, e.g. to `30`, for a narrow lidar on a robot with a good gyro: after a fast turn such a lidar can face unmapped space, and the whole-circle search can fit its scan to another wall. On an AgiBot X2 recording (100° view) one replay took a 120° wrong turn that way and ended 107° off; capped at 30° its heading error at the 95th percentile went from 133° to 13°, and the other two replays were unchanged. `0` turns heading recovery off: on the same recording any heading search, even 30° wide, made the map less consistent once lidar odometry and the gyro were holding the heading (see `paint_polish`) |
| `paint_polish` | SLAM | With lidar returns at more than one height (several lidars, or a 3D lidar cut into height bands), nudge each mapping scan a few centimeters to where its best height's walls sit on the map before painting it (default `true`). `false` paints where the pose says; a scan whose walls miss the map is still refused. Turn it off when lidar odometry tracks well and the map is thin: on an AgiBot X2 recording (100° chest lidar) the nudges fit sparse walls to the wrong place, and turning them off, with `heading_recover_max_deg: 0`, raised the share of scan returns that land on the map's own walls from 65.9% to 68.5-73.6% (means of six replays each, against `heading_recover_max_deg: 30` with polish on), and median position error against the recorded track (a reference, not ground truth) went from 61 to 48 cm. Replays of that recording are chaotic: one point more or less in some frames moved a six-replay mean by 5 points |
| `movement_sensor_velocity_convention` | SLAM | The axes of the movement sensor's `GetLinearVelocity` when they differ from the base's: `viam` (Y-forward) or `x_forward`. Readings are turned into the base's axes as they are read. An AgiBot X2's leg odometry reports +x forward while its base drives on `linear.y`, so it needs `x_forward` with the default `base_velocity_convention`. Unset (default): the same as `base_velocity_convention` |
| `movement_sensor_pose` | SLAM | `true`: take the movement sensor's own pose (`GetPosition`, its latitude and longitude carrying map y and x in meters, with `GetOrientation`'s heading) instead of adding up its velocities. For a sensor that is odometry already, such as lidar-inertial odometry (`viam:agibot:x2-lio`): adding up its velocities at the sampler's rate would only add error. The sensor must report position and orientation. `false` (default): velocities, as for wheels and legs. With lidar-inertial odometry, nav-stack's own lidar odometry is redundant: set `plane_odometry` to `off`. `true` also makes SLAM lean on that pose: scan fits correct its slow drift over seconds instead of being taken nearly whole after every turn (the wheel figures assume skidding), and a pose jump of 0.5 m or 10° or more from the periodic relocalize or the mapping revisit check applies only once two checks from different places (`localize_jump_view_m` / `localize_jump_view_deg` apart) ask for the same correction. A narrow lidar's single scan can fit two places, and a robot standing still sees the same view at every check. While mapping, the map is drawn at that pose as is: scan matches do not pull it, no position search runs, and scans (a turn's too) are painted without first having to fit the map. Loop closures and the mapping revisit check (two views) still correct it |
| `localize_jump_view_m`, `localize_jump_view_deg` | SLAM | With `movement_sensor_pose`: how far apart, or how much turned, two confirmations of a pose jump must be (default `0.5` m, `20`°). While a jump waits for another view, the check's status is `awaiting_view` and the published pose still holds, so navigation keeps driving |
| `scan_max_age_s` | SLAM | Safety cutoff for the `/scan` publish path: if the lidar reports a cache age (`get_laser_scan` `age_s`) above this, skip publishing that cycle rather than feed SLAM/builtin nav a stale, misregistered scan (default `2.0`) |
| `scan_rate_hz` / `odom_rate_hz` | SLAM | Builtin SLAM tick rate is `max(scan_rate_hz, odom_rate_hz)` (default `10` each). Scan matching stays throttled (~3 Hz) separately. Each match searches ±0.2 m / ±8° around a pose that already fits the scan, and a coarse ±0.6 m / ±24° pass first when it does not (a skid or a spin). Idle, a drift-sized step (≤0.15 m / 8°) applies at once and a larger jump needs two agreeing frames with no rival peak. While a goal is active the same drift step applies when the pose fits (prior ≥ 0.25), the base is not turning hard, and no second wall scores within 0.08 of the winner; a larger slip is walked in at that step only from a strong lone peak (≥ 0.45). `slam_diagnostics.drive_applies` counts those |
| `odom_sample_hz` | SLAM | Builtin SLAM reads the movement sensor in its own loop at this rate (default `20`, `0` = once per SLAM tick as before) and sums the gyro between real readings. The tick takes the newest reading, so a slow tick no longer stretches one turn-rate sample across the whole gap: on a robot whose SLAM ticked at 4.4 Hz, a turn reversed inside one 0.25–0.6 s gap had been refused as a 39° odometry jump. A step is still refused as a jump when the sampled gyro did not see that turn (an odometry pose reset, a magnetometer snap). A `heading_sensor` is read by the sampler too (unless fresh `imu_shm_name` data is used), so the tick never waits on it; read on the tick it had stalled SLAM 1.1–1.3 s at a time. `odom.sampler` in `get_status` shows the rate, whether it runs and reads the heading, heading read failures, and the longest gap between readings |
| `plane_odometry` | SLAM | Lidar odometry: builtin SLAM takes the robot's motion from registering lidar frames against a rolling map of small flat patches (walls, cabinet sides, pillars), solving x, y and heading; the movement sensor's motion is only the starting guess, and carries the pose between frames. `auto` (default): always for 3D lidars (point clouds with height), and for 2D lidars only while the wheels slip (below). `on`: always, for 2D lidars too. `off`: never. A robot whose wheels slip (mecanum wheels driving sideways, a skid) no longer drags the map with it: on IILABS 3D's recordings (Livox Mid-360, motion-capture ground truth) mapping went from 35 / 16 cm (live / final map) to 3.6 / 2.3 cm on the mecanum run and from 24 / 25 cm to 1.8 / 2.1 cm on the wheel-slip run (each the mean of three replays; one run's live figure moves by a centimeter or so with replay timing), and localizing from 13 m lost to 3.5 cm on the wheel-slip run. Each point is compared at its own height, so `z_min`/`z_max` can stay as wide as obstacles need. Where the movement sensor reports its orientation, a 3D frame taken on a ramp is leveled by the robot's lean first (a lean under 1.5° from where the sensor stood on level floor is left alone), and a 2D scan taken leaning more than 2° is not used (it sees the floor ahead): the wheels carry the pose there. **2D lidars under `auto`:** with good wheels a 2D lidar's odometry is the noisier of the two (on LILocBench, localizing came out 0.5 to 2 cm worse with `on`), so SLAM keeps the robot's own odometry, untouched, and the lidar odometry only watches it, five scans a second. The wheels are slipping when the two disagree steadily and by more than half of what the wheels report: by more than 4° of heading over about 3 s, or by more than 8 cm of travel over about 1 s, while the wheels report motion. SLAM then follows the lidar until the two agree again for 2 s, and the robot's own odometry carries on from there. On the same dataset's 2D lidar, the wheel-slip run (the wheels report up to 6° a second of turning that does not happen) maps at 2.3 / 2.2 cm where it ended 6.4 m off, and localizes at 2.9 cm where it ended 8.9 m off; on LILocBench and OpenLORIS it never takes over and every result is unchanged. It needs odometry that reports a pose: a robot with velocities only is not watched. `on` suits a 2D-lidar robot whose wheel odometry is poor all the time (mecanum wheels). About 3 ms a 3D frame and 1 ms a 2D scan. `plane_odometry` in `get_status` shows whether SLAM is following the lidar now (`active`), whether a 2D lidar is being watched (`watching`), `slip` and how many times it has been seen (`slips`), frames registered, frames where the guess stood, and points matched. If registering a frame ever fails, lidar odometry stops, says why once in the log and in `error`, and SLAM carries on from that pose with the robot's own odometry |
| `level_3d_clouds` | SLAM | `true` (default): each 3D lidar's cloud (and a depth camera's) is turned level by the robot's lean, the roll and pitch its movement sensor reports, before the height band is cut, for mapping, lidar odometry and navigation's obstacles alike. A robot that leans otherwise cuts the floor ahead into the band: an AgiBot X2 stands about 5° nose-down, and 44% of the points in its 0.15-2 m band were floor from about 2 m out, a wall that moved with the robot; leveled, the floor in its cloud comes out within 0.5° of flat while it stands. Leveling starts once the lean passes 1.5° and lasts until it is back under 1°: below that an IMU's lean is mostly its own wobble (about 0.5 ± 0.3° on IILABS 3D's level floor), and leveling by it moved the band from frame to frame and made SLAM 1-2 cm worse there, while on IILABS 3D's ramp run leveling takes live mapping error from 10.1 to 2.5 cm and the final map from 9.3 to 5.5 cm (means of three replays; its level-floor runs move by under a centimeter either way). 2D lidars are never leveled, and nothing changes when the movement sensor reports no orientation or its newest reading is over a second old. A wheel or leg odometry sensor's orientation is read only from the first 3D cloud on, so a robot with 2D lidars makes no extra call. The lean is the movement sensor's, turned by its mount's yaw: a sensor on a part that tilts against the base (a humanoid's torso above its waist) levels the base only as well as that part follows it. `false`: clouds are placed by the mount alone. |
| `gyro_still_bias` | SLAM | With a movement sensor that reports wheel speed (default `true`): while the wheels report no speed and the gyro shows no real turn (under 2°/s for 0.5 s), hold the heading and learn the gyro's zero, then take that zero off every reading. Without it a parked robot's heading creeps with the gyro's bias: on a robot whose gyro read +0.068°/s at rest, SLAM's heading turned about 2° a minute and the walls drawn meanwhile came out thick and swirled. The learned zero is capped at 1°/s. Sensors without wheel speed are unchanged. `odom.gyro` in `get_status` shows `bias_deg_s`, `still` and `held_deg` (gyro turn left out while held) |
| `control_rate_hz` | Nav | Builtin nav control rate (default `10`). Local costmap refreshes separately (`builtin.local_costmap_rate_hz`, default `10`) so follower ticks stay cheap |
| `cmd_vel_timeout` | Nav | Seconds the control loop may go without sending a command while the robot moves before nav stops the base itself (default `1.0`, `0` = off). A Viam base keeps its last command, so a control tick that stalls otherwise leaves the robot moving: on one robot a 28 s tick kept it turning in place throughout. A lower value catches a stall sooner, but stops a robot whose loop is merely slow: with SLAM busy in the same process, one robot's loop went up to 0.67 s between commands in ordinary driving. Each stop is logged and counted in `drive.watchdog_stops` in `get_status`. A maneuver search for a turn the body cannot make where it stands (`maneuver: turn blocked ...` in the log) also runs at most 0.1 s per tick, with the robot standing still until it finishes, and gives up after 5 s |
| `localize_subprocess` | SLAM | Run `global_localize` / periodic relocalize scoring in a dedicated subprocess so the matcher never holds this process's GIL (default `true`). Falls back in-process on error; health in `status.localize_worker` |
| `obstacles_only_rate_hz` | Nav | Background refresh rate for `obstacles_only` depth cams (default `5`). Control tick never awaits GetPointCloud; prefer POSIX `shm_name` for 10–20 Hz |
| `avoid_obstacles_above_cart` | Nav | Remember depth returns after they leave the vertical view, and do not drive under them. Band is the camera's returns up to `z_max` (default `true`) |
| `cart_height_m` | Nav | Optional. When set, only depth returns above this height (m, floor to the top of the cart) are remembered as overhead |
| `periodic_relocalize_still_bad_score` | SLAM | While still, a tick match score ≤ this (default `0`) marks the published pose unexplained. The watchdog tries the 1 m parked window and stays local while a pose exists. |
| `periodic_relocalize_bypass_startup_after_s` | SLAM | Cancel a stuck startup localize after this many seconds (default `90`) so the drift watchdog can recover. |
| `builtin SLAM` | SLAM | Common builtin SLAM params (resolution, max_laser_range, etc.) |
| `slam_params` | SLAM | Advanced map/scan tuning keys (merged into engine defaults) |
| `max_linear_velocity` | Nav | Forward/backward speed cap in m/s (default `0.6`). This is along the base's forward axis whatever its frame convention — Viam `linear.y` on a standard Y-forward base. Every navigation command, including backups and the simple `go_to_*` commands, is clamped to it. Legacy name `max_vel_x` is still accepted; `max_linear_velocity` wins if both are set |
| `robot_radius`, `max_vel_theta`, … | Nav | Top-level footprint / velocity limits. Without a rectangular footprint, `robot_radius` sizes the collision guard's body (a `2 × robot_radius` square), and the live "path blocked" check samples a 0.10 m band around the route |
| `kinematics`, `max_vel_y`, `slide_max_m`, `min_turning_radius_m` | Nav | How the base moves: `differential` (default), `crab`, `omni` or `ackermann`, with the sideways speed cap, how far from the goal a sideways base slides instead of turning, and a car's tightest turn. See [Bases that move sideways](#bases-that-move-sideways) |
| `safety_arc_deg`, `safety_arc_center_deg`, `safety_arc_outside_max_velocity` | Nav | For a robot whose certified safety sensor covers only part of the way around it: the width of the arc of travel directions the sensor covers, where the arc's center points, and the top speed (default `0.3` m/s) of any part of the body moving in a direction outside the arc. Unset, there is no such limit. See [Speed outside a safety sensor's arc](#speed-outside-a-safety-sensors-arc) |
| `clearance_m` | Nav | **Hard buffer past the body, on each side** (default `0.2` m). Same inscribed radius for the global planner costmap and the local costmap: half-width (or `robot_radius`) + `clearance_m`. Soft inflation, if any, starts outside this. Set `0` for a body-only hard disk |
| `inflation_margin_m` | Nav | Optional soft-cost band **past the hard clearance** (additive). E.g. a 0.295 m half-width with `clearance_m: 0.2` and `inflation_margin_m: 0.05` is hard out to 0.495 m and soft out to 0.545 m |
| `local_inflation_margin_m` | Nav | Extra soft band past the hard clearance for **live scan hits** in the rolling local costmap (additive). Unset means live hits are hard-clearance only |
| `footprint_width_m`, `footprint_length_m` | Nav | **Recommended for non-square robots.** Given both, planning clearance uses the half-**width** (what must fit through a gap) while rotating in place is gated on the half-**diagonal** (what the body sweeps). A single `robot_radius` has to cover both, so it must be the half-diagonal — which seals every gap narrower than `2 × robot_radius` even where the robot easily fits (a 0.59 m-wide robot refusing an 0.84 m doorway). Also sizes the skid-steer arc envelope from the track. Every command is checked by a **footprint collision guard**: the exact rectangle (padded by `clearance_m`, clamped to 0.04–0.08 m) is projected along the commanded arc against live scan returns and static map walls; speed is regulated by distance-to-collision, a blocked arc is replaced by the nearest free forward arc, and rotation in place happens only when the corners' sweep is free. The guard never reverses — backing up is a supervisor recovery (shared
`escape` policy: hold → turn → reverse, with one rear-clear gate and one
reverse command). Base deadband / crawl floors live in `base_envelope` and
are shared by the guard, the drive sanitizer, and recoveries so a twist that
looks nonzero always reaches the wheels. Omit both to fall back to a square body of `2 × robot_radius` |
| `xy_goal_tolerance`, `yaw_goal_tolerance` | Nav | Goal arrival tolerances (m / rad). Also accepted under `builtin` |
| `timeout_s` | Nav (`builtin`) | Minimum per-goal timeout (default `300`). Long routes get 3× their full-speed drive time instead (`3 × length / max_linear_velocity`); time stopped for localization does not count |
| `nav_loc_refine_on_disagree` | Nav (`builtin`) | When the current lidar scan is a poor explanation of the map at the published pose, run a local `check_localization`. Severe disagreement (≈`disagree_frac ≥ 0.5` or negative match scores) **stops**, runs **one stopped recovery** (wider / trusted re-localize), then resumes if the pose clears — otherwise holds (needs two consecutive clear checks before drive resumes, to avoid stop/go). If SLAM already trusts the pose (`good_match`, ~0 shift, score ≥ `0.5`), leftover beams are treated as map change and nav **continues** with travel backoff (`continue_trusted`) instead of parking forever. Mild leftovers may resume after two tries (not `localization_lost`). Cruise force-apply stays ≤ `1.0` m / `30°`. Does **not** enable `periodic_relocalize_during_navigation` |
| `nav_loc_refine_margin_m` / `_map_max_m` / `_min_frac` / `_min_beams` | Nav (`builtin`) | A beam counts when the map claims a wall within `2.5` m; it votes bad-loc when lidar is ≥ `0.8` m farther. Trigger at `22%` of those beams. A second try runs only when the residual is still severe; the path is replanned only if the refine moved the pose |
| `nav_loc_refine_max_tries` / `_cooldown_s` / `_period_s` / `_check_every_m` | Nav (`builtin`) | Two local refine attempts (default), `0.5` s between them, check about every `0.75` s or `2` m of travel |
| `nav_loc_refine_apply_max_m` / `_apply_max_deg` / `_apply_min_score` | Nav (`builtin`) | Force-apply cap (default `1.0` m / `30°` / score `0.35`). SLAM also enforces `localize_mid_nav_apply_max_*` so a re-match cannot teleport past that size mid-drive; a 2 m / 0.17 twin is refused |
| `nav_loc_lost_fail_s` | Nav (`builtin`) | While localizing, SLAM's `localization_state` turning `lost` mid-goal stops the base and repeats the stopped recovery search (wider local window) every 2 s. A correction resumes the goal with a replan; still `lost` after `30` s fails it with `localization lost: …` and the suggested action. Ignored while mapping |
| `min_cmd_vel_x`, `min_cmd_vel_theta` | Nav | Optional stiction floors (default **off** / `0`) for simple `go_to_*` motion. Legacy aliases: `simple_min_vel_x` / `simple_min_vel_theta` |
| `resolution`, `max_laser_range` | SLAM | Map cell size (m) and lidar range used for matching/mapping. Also accepted under `map` |

Example with map resolution tuning:

```json
{
  "name": "slam",
  "model": "viam-labs:nav-stack:slam",
  "attributes": {
    "base": "my-base",
    "movement_sensor": "odometry",
    "lidars": [{ "name": "front-lidar" }],
    "mode": "localizing",
    "maps_dir": "/root/.viam/nav-stack/maps",
    "active_map": "ground-floor",
    "resolution": 0.05,
    "max_laser_range": 25.0,
    "global_localize_on_start": true,
    "global_localize_on_start_options": {
      "map_source": "live",
      "full_map": true
    },
    "global_localize_on_start_refine": true,
    "global_localize_on_start_refine_delay_s": 8.0,
    "global_localize_on_start_refine_max_passes": 3,
    "global_localize_on_start_target_score": 0.7,
    "global_localize_on_start_target_ray_mae_m": 0.4,
    "global_localize_on_start_post_apply_refine": true,
    "global_localize_on_start_post_apply_refine_delay_s": 8.0,
    "global_localize_on_start_post_apply_refine_options": {
      "map_source": "live"
    },
    "global_localize_on_start_refine_options": {
      "local_yaw_window_deg": 120.0
    }
  }
}
```

Startup auto-localize evaluates candidate poses first (`apply: false`) and only
publishes the best pose at the end, so early weak passes do not lock in a bad seed.

**Scan freshness / capture-time stamping.** When the lidar (e.g. `viam-labs:mir-base`)
reports a per-scan cache age (`age_s`) in its `get_laser_scan` output, scans are
stamped at its capture time (`read_start - age_s`) instead of read
time. This keeps obstacles and scan-match registered where the robot actually was
when the scan was captured — important on a moving/rotating robot where a cached
scan stamped "now" would smear geometry and drive localization off. Scans older than
`scan_max_age_s` are dropped for the SLAM path. Producers that don't report `age_s`
fall back to read-time stamping (unchanged behavior).

`mode` changes take effect on reconfigure (or via `start_mapping` / `start_localizing` DoCommands).

For a **bare IMU** movement sensor (Wit, etc. with accel + gyro, no wheel pose), `/odom` yaw is integrated from **gyro Z only**. Absolute `orientation` / AHRS yaw from `get_readings()` is not snapped into the odom pose. With `map_when_still`, published TF **XY stays frozen** (IMU accel must not be the slam prior) while gyro yaw still updates for the App arrow; builtin SLAM uses that odom yaw as its match prior. **Duplicated corridors after driving a loop** are usually failed loop closure (gyro drift) — pause often facing clear walls and prefer smaller circuits. Do **not** loosen `loop_match_minimum_chain_size` / `loop_search_*` aggressively; that trades missed closures for false corridor snaps and warped ghost maps.

**Wall-line yaw correction (anti-banana).** Long straight walls drawn as curves usually mean gyro heading walked off while driving parallel to the wall. With `map_when_still` + point-cloud lidars, `wall_yaw_correction` defaults **on**: each accepted pause scan looks for a long side wall (≥ `wall_yaw_min_length_m`) and soft-corrects `/odom` yaw by at most `wall_yaw_max_step_deg` (blended by `wall_yaw_blend`) so the wall lines up with robot +X. Status field `wall_yaw` reports the last observation. Disable with `"wall_yaw_correction": false` if a cluttered side repeatedly misleads the fit.

For **Viam wheeled bases** (`rdk:builtin:wheeled`) and **MiR250** (`viam-labs:mir-base`), keep the default `"base_velocity_convention": "viam"` so forward builtin nav commands map to Viam `linear.y` (Viam wheeled / MiR expect forward on Y, not X). Use `"x_forward"` only for bases that drive on `linear.x`. Legacy `"mir"` is accepted and normalized to `"viam"`. Odometry from `viam-labs:mir-base:movement` is already X-forward and does not need swapping. Nav-stack stops builtin nav motion with `set_velocity(0)` (not `Base.stop()`), so MiR Manualcontrol and `go_to_location` keep working after a navigation cancel or goal completion.

The MiR250 is **differential drive** — use `"kinematics": "differential"` (the default). Configuring `crab` or `omni` makes builtin nav command sideways velocities the robot cannot execute. Tune lookahead / tolerances under the `builtin` attribute block.

For **MiR** movement sensors (`viam-labs:mir-base:movement`), the bridge reads a single `get_readings()` per odom tick. It uses **`odom_position_x_m` / `odom_position_y_m` / `odom_yaw_deg`** when present (true `/odom` frame from mir-base ≥ the odom-fields update). Map-frame `position_x_m`/`position_y_m` and fused `yaw_deg` are **not** used for `/odom` — builtin SLAM needs a smooth odom frame. Until mir-base exposes the odom fields, orientation falls back to velocity integration; upgrade mir-base or patch it to publish `odom_*` keys from the parsed `/odom` message. Raise mir-base's bridge timeout (≥5 s, on the `viam-labs:mir-base` component, not this module) and `scan_rate_hz` / `odom_rate_hz` (e.g. `15`–`20`) if updates lag.

### Navigation service

**Breaking change:** both navigation models are `rdk:service:navigation` (previously
`rdk:service:motion`). Update robot configs accordingly; attributes are unchanged.
`DoCommand` still accepts the meters/radians payloads in
`docs/navigation-docommands.md`. Prefer the typed Navigation methods for
locations, routes, zones, and motion.

```json
{
  "name": "nav",
  "api": "rdk:service:navigation",
  "model": "viam-labs:nav-stack:navigation",
  "attributes": {
    "slam_service": "slam",
    "base": "my-base",
    "kinematics": "differential",
    "robot_radius": 0.22,
    "footprint_width_m": 0.59,
    "footprint_length_m": 0.72,
    "max_linear_velocity": 0.4,
    "max_vel_theta": 1.0,
    "clearance_m": 0.2,
    "xy_goal_tolerance": 0.25,
    "yaw_goal_tolerance": 0.35,
    "nav_backend": "builtin",
    "builtin": {
      "replan_period_s": 1.0
    }
  }
}
```

#### Car-like (Ackermann) bases

For bases that cannot turn in place, set `"kinematics": "ackermann"` and the
tightest radius the base can drive (set it a little above the mechanical minimum):

```json
"kinematics": "ackermann",
"min_turning_radius_m": 0.8
```

- **Driver contract:** nav-stack sends `SetVelocity(linear, angular)` and never sends
  v≈0 with ω≠0, sideways velocity, or |ω/v| > 1/R. The base driver converts that to a
  steering angle (δ = atan(L·ω/v)) and clamps at its own maximum.
- **Motion:** navigation drives arcs. Turns it can't make on an arc (route behind,
  tight spots, the goal heading) use multi-point turns found by a local search, and
  stuck situations reverse instead of spinning. A hallway turnaround needs about
  2.5 × R of corridor width. The global grid planner is unchanged, so it can route
  into a dead end narrower than a multi-point turn; that goal then fails.
- **Footprint guard:** required (on in normal config).
- **Simple `go_to_*` DoCommands** are reactive (no planner): on a car they stop at the
  position without aligning heading, and a goal inside the turning circle (e.g. closer
  than R off to the side) can circle until the 120 s timeout. Use the navigation
  service for those.
- **Hardware check:** drive a full-lock circle and confirm its radius matches the
  config; then try one hallway turnaround and one goal that needs a heading change.

#### Navigation API

Map-frame positions are `common.Pose` values in **millimeters** and **degrees**
(planar OrientationVector: `o_z=1`, yaw in `theta`). Zone geometry lengths are
millimeters. Speed limits are meters/sec. `DoCommand` stays in meters and radians.

```python
from viam.proto.common import Pose
from viam.services.navigation import NavigationClient, Position

nav = NavigationClient.from_robot(robot, "nav")
await nav.navigate_to_point(
    Position(pose=Pose(x=3500, y=-1000, z=0, o_x=0, o_y=0, o_z=1, theta=0))
)
status = await nav.get_navigation_status()
await nav.cancel()
```

`GetNavigationStatus` reports the goal state (`ACTIVE`, `SUSPENDED`,
`SUCCEEDED`, `FAILED`, `CANCELED`). `NavigateTo*` returns once the goal is
accepted. `PlanToPoint` / `PlanToLocation` preview a path; `ExecutePlan` drives
it. `GoTo*` is the direct closed-loop hop. `DoCommand` remains for diagnostics
(`get_trace`, `test_drive`, `describe_motion`) and for existing scripts.
Tune replan rate and recoveries under the `builtin` attribute block
(`replan_period_s`, `recovery_wait_duration_s`, backup settings). Changes apply
on reconfigure.

The follower drives arcs through bends and only stops to turn in place when the
path ahead bears more than `builtin.rotate_in_place_rad` off the heading
(default 1.05, 60 degrees), turning until it is under `builtin.rotate_exit_rad`
(default 0.44, 25 degrees). For a base that turns slowly or tracks arcs badly,
lower both, for example to 0.26 and 0.09, and it turns, drives straight and
turns again.

#### Bases that move sideways

`kinematics` says which velocity commands the base accepts, not what its
wheels are:

| `kinematics` | Commands nav sends | Examples |
|---|---|---|
| `differential` (default) | forward/back and turn | skid-steer, two-wheel drive, MiR |
| `crab` | that, or forward/back and sideways, but never sideways while turning | four-wheel steering with Ackermann and crab modes, such as an AgiBot G2 |
| `omni` | any mix of forward, sideways and turn | mecanum, omni wheels, swerve |
| `ackermann` | forward/back on arcs no tighter than `min_turning_radius_m`; never turns in place | car-like bases; see [Car-like (Ackermann) bases](#car-like-ackermann-bases) |

A `crab` or `omni` base uses sideways motion in two places:

- **The end of a path.** Over the last `slide_max_m` (default 1.0 m; 0 turns
  it off) it slides toward the goal, holding its heading, and turns to the
  goal heading once there. A goal beside or just behind the robot is reached
  without turning twice. An `omni` base turns toward the goal heading as it
  slides. If the slide has no room, that stretch is driven like a
  `differential` base.
- **Tight spots.** When a turn does not fit where the robot stands, the
  maneuver search can also slide left or right, such as stepping off a wall
  to make room to turn.

`max_vel_y` caps sideways speed (m/s; default half of `max_linear_velocity`).
The collision guard checks every slide against the full footprint, including
arms and other parts that reach past the base. Nav sends sideways velocity as
Viam `linear.x`, positive to the robot's right.

#### Speed outside a safety sensor's arc

A robot certified with a personnel-detection sensor may move at full speed
only toward what that sensor covers. A sensor rated to detect a person within
80° of straight ahead covers a 160° arc; reversing, sliding sideways and
whatever swings out in a turn are outside it and have to stay slow. Three
attributes tell nav about the arc:

| Attribute | Meaning | Default |
|---|---|---|
| `safety_arc_deg` | Width, in degrees, of the arc of travel directions the sensor covers (`0` to `360`; `0` means no direction is covered) | unset: no limit |
| `safety_arc_center_deg` | Where the middle of the arc points, in degrees from straight ahead, positive to the left (`-180` to `180`) | `0` |
| `safety_arc_outside_max_velocity` | Top speed, in m/s, of any part of the body moving in a direction outside the arc | `0.3` |

```json
"safety_arc_deg": 160
```

With that setting:

- **Inside the arc** (straight ahead and up to 80° to either side) speed is
  capped by `max_linear_velocity` as before. Set that to the speed the safety
  system was validated for.
- **Reversing and sliding sideways** are held to 0.3 m/s.
- **Turning is limited by the body's size.** In a turn each point of the
  body's outline moves its own way, and some move in directions outside the
  arc: in a turn in place one front corner swings forward, the other
  backward. The turn rate is held so the fastest such point stays at
  0.3 m/s. A 0.6 × 0.5 m base, whose corners are 0.39 m from its center,
  turns in place at up to 0.77 rad/s. Arms and attachments that reach past
  the base count too, and slow a turn more. At startup the service logs the
  turn-in-place limit for the base alone.
- **A command over the limit is slowed as a whole** (forward, sideways and
  turn together), so the robot follows the same path more slowly.

The limit applies to every command nav sends the base: navigation, including
backups, recoveries and slides, the simple `go_to_*` commands and
`test_drive`. While it is slowing navigation, the status `progress` carries
`safety_arc_limited: true`. A setting nav cannot read is a configuration
error, never a missing limit, and a limit that cannot be worked out stops
the base.

Take the arc's width and the speed from the robot's own safety assessment.
This keeps nav inside the safety system's limits so that system does not have
to stop the robot; nav itself is not safety-rated, and the certified system
must still enforce its limits.

### Navigation with an external SLAM service

Use `viam-labs:nav-stack:navigation-external` to drive builtin navigation from **any** `rdk:service:slam` (for example a third-party RTAB-Map module). Same Navigation service as `navigation`; map/pose come from the SLAM service (`GetPosition`, `get_grid`), scans from configured lidars, and drive from `Base.SetVelocity`.

- `slam_service` names an `rdk:service:slam` dependency. It must support `GetPosition()` and a `get_grid` DoCommand returning `{rows, cols, xMin, yMin, cellSize, data}` with int8 cells (`-1`/`0`/`100`).

```json
{
  "name": "nav",
  "api": "rdk:service:navigation",
  "model": "viam-labs:nav-stack:navigation-external",
  "attributes": {
    "slam_service": "rtabmap",
    "base": "my-base",
    "kinematics": "differential",
    "lidars": [{ "name": "mid360", "scan_source": "point_cloud" }],
    "movement_sensor": "mid360-imu",
    "imu_odom_mode": "accel_only",
    "lidar_odom_enabled": true,
    "robot_radius": 0.22,
    "max_linear_velocity": 0.4,
    "clearance_m": 0.2
  }
}
```

Optional attributes: `trust_movement_sensor_pose` (default `false`), `snap_heading` (default `false`), plus the same lidar/odometry tuning fields as the SLAM service and the same `builtin` block as `navigation`. The built-in `navigation` model is unchanged; use it when you map with `nav-stack:slam`.

### Explore service (autonomous mapping drive)

`viam-labs:nav-stack:explore` drives the robot to the edges of what has been
mapped until nothing reachable is left unexplored (or an optional time budget
runs out), so builtin SLAM maps the space, then saves the map and returns to
where it started. It is a client of the SLAM and navigation services and never
drives the base directly except to stop.

```json
{
  "name": "explore",
  "api": "rdk:service:generic",
  "model": "viam-labs:nav-stack:explore",
  "attributes": {
    "slam_service": "slam",
    "navigation_service": "navigation",
    "base": "my-base",
    "max_linear_mps": 0.4,
    "home_tolerance_m": 0.5,
    "min_frontier_m": 0.5
  }
}
```

`start` refuses, before anything moves, unless the SLAM service is in
`mapping` mode (`start_mapping`).

The robot turns as fast as the navigation service's `max_vel_theta` allows
(default 1.5 rad/s, about 86°/s). Builtin SLAM holds the scans it takes during
an in-place turn and draws them once the robot is still and a scan lines up
with the map.

DoCommands:

| Command | Args | Reply |
| --- | --- | --- |
| `start` | optional `duration_s` | `{"started": true}` (plus `duration_s` when given) or `{"error": "..."}` |
| `stop` | — | `{"stopping": true}`; the finish sequence runs as when exploring ends |
| `status` | — | `{phase, elapsed_s, goals, waypoints, goals_failed, frontier_count, unreachable_frontiers, coverage_cells, keyframes_used, decision_ms, last_error, relocations}`, plus `duration_s` / `remaining_s` with a budget, `goal` and `waypoint` while driving to one and `home` once known |

How it picks where to go, once a second while the robot drives:

- **Frontiers** are known free cells next to unknown space. Unknown holes up to
  about 0.2 m wide (gaps between lidar rays) are filled first, frontier cells
  within the robot's radius plus 0.2 m are ignored (its body and the lidar's
  minimum range), and frontiers shorter than `min_frontier_m` are dropped.
- **One wavefront** from the robot over known free space, kept the robot's
  radius away from walls, gives the path length to every reachable cell at
  once. Each frontier's goal is the reachable cell closest to it, nearest the
  robot. No path is planned per candidate; the map is read in-process from the
  SLAM service when both run in this module (otherwise through `get_grid`).
- **Cost** = path length + 1.0 m per radian of turn − 0.3 × frontier length
  (capped at 6 m). The cheapest frontier wins, once it has been found in 3
  scans in a row: small frontiers flicker in and out as the map settles.
- **Short legs.** Nav is sent waypoints at most 4 m of path ahead along the
  wavefront route, not the frontier itself: nav stops and plans the whole
  path before moving, and a long plan can take many seconds on a busy host.
  Waypoints prefer cells with 0.2 m of extra room from walls and face along
  the route.
- **The robot keeps moving.** The next waypoint is sent when the current one
  is within 1 m, so nav does not stop and turn on the way. A goal whose
  frontier is already seen is dropped unless its waypoint is on the way to
  the next goal, and a live goal is only replaced by one at least 2 m
  cheaper, and not in its first 5 s.

A goal fails when nav reports a failure, it becomes unreachable, the path to
it has not shrunk by 0.3 m in 30 s, or nav arrives and its frontier is still
there (glass, a drop, something below or above the lidar). Failed goals are
blacklisted for 10 minutes within 1 m; `unreachable_frontiers` counts what is
left out that way, so a run that ends with it above zero has gaps in the map.
Ten failures in a row end the run. Two goals in a row that time out with the
robot still in the same place end it at once with `last_error` "robot cannot
move from (x, y)" and no drive home: it is boxed in and needs moving by hand.

**When scans stop being painted** (builtin SLAM's `paint.held_s`, read every
tick), nothing new is being mapped and the pose is running on wheel odometry.
After 6 s of that explore gets the robot back onto the map by itself:

1. It cancels the goal and stands still for 6 s (`phase` `relocating`). SLAM
   searches for the robot every 2 s, and a stopped scan is the cleanest it gets.
2. If scans are still not being painted, it drives back along its own trail to
   where the map was last being painted: 2 m back, then 5, 10 and 20 m. It
   stops the moment scans are painted again (two ticks in a row) and goes back
   to exploring. Nothing else counts as being back on the map, including
   SLAM's search reporting that nowhere nearby fits better.
3. If the trail runs out first, the run ends where the robot stands with
   `last_error` "lost near (x, y)" and no drive home, for a person to
   relocalize it.

The first time this happens somewhere the robot goes straight back for another
try. If it happens again within 3 m of an earlier time, the frontier it was
heading for fails like any other goal and is skipped for 10 minutes.

`relocations` counts how often this happened in a run.

**When SLAM has a jump to confirm.** The mapping revisit check moves the pose
by meters only after two looks that agree. While it is between them (its
status is `awaiting_confirm`), explore cancels its goal and stands still
(`phase` `relocating`), and scans painted again do not count as being back on
the map. SLAM paints nothing in that time (`paint` state
`held_pose_in_doubt`) and takes its second look about 3 s after the first.
Then explore carries on from wherever the pose is. A jump still undecided
after 30 s is left to SLAM and not waited on again for a minute.

Exploring ends when three scans in a row find no reachable frontier, when
`duration_s` runs out, on `stop`, or on an unrecoverable error. **Finish**:
cancel, `optimize`, `save_map`, navigate home (one retry), else stop in place.
The map is saved before the drive home. A `stop` received while finishing skips
the retry of the drive home. Any error from a SLAM or navigation call ends the
run through the same finish sequence and is reported in `last_error`. A lost
pose or an unhealthy SLAM is waited out for 60 s (`phase` `waiting_for_pose`,
at the start of a run or during it), then the run finishes with `last_error`
"no trusted pose for 60 s" and the reason navigation gave. A `stop` ends the
wait within 5 s.
Moving obstacles are left to the navigation service's local costmap.

### Builtin simulation (no hardware)

Bring up slam + navigation against a raycast floorplan so you can **map**, **localize**, **plan/execute** paths (including from nav-stack-ui), and **repeat** the same path after a pose reset — without real lidars or a wheeled base.

Architecture:

- `viam-labs:nav-stack:sim-base` — real Viam Base; `SetVelocity` / teleop update a shared `SimWorld`
- SLAM `sim.enabled` — in-process `SimSensors` (raycast lidar + integrated odom); no Camera deps
- Real `slam` / `navigation` / optional `nav-camera` APIs unchanged for the UI

Example fragment (configure `sim-base` **before** slam so the world exists; slam may also create it):

```json
{
  "components": [
    {
      "name": "sim-base",
      "api": "rdk:component:base",
      "model": "viam-labs:nav-stack:sim-base",
      "attributes": {
        "world_name": "default",
        "seed_x": 1.0,
        "seed_y": 1.0,
        "seed_theta": 0.0
      }
    }
  ],
  "services": [
    {
      "name": "slam",
      "api": "rdk:service:slam",
      "model": "viam-labs:nav-stack:slam",
      "attributes": {
        "base": "sim-base",
        "slam_backend": "builtin",
        "mode": "mapping",
        "sim": {
          "enabled": true,
          "world_name": "default",
          "seed_x": 1.0,
          "seed_y": 1.0
        }
      }
    },
    {
      "name": "nav",
      "api": "rdk:service:navigation",
      "model": "viam-labs:nav-stack:navigation",
      "attributes": {
        "slam_service": "slam",
        "base": "sim-base",
        "nav_backend": "builtin"
      }
    }
  ]
}
```

Notes:

- Default world is a built-in L-corridor; set `sim.map_path` / `map_path` on sim-base to a `.npy` grid (+ optional sibling `.json` with `resolution`, `origin_x`, `origin_y`).
- Lidars and movement sensors are omitted when `sim.enabled` is true.
- Reset pose for repeatable runs: `sim-base` DoCommand `{"command": "reset"}` (optional `x` / `y` / `theta`).
- Inject obstacles the map does not know about: `sim-base` DoCommand `{"command": "add_obstacle", "x": 2.0, "y": 1.0, "radius_m": 0.3}` (returns an `id`) and `{"command": "clear_obstacles"}`; `get_pose` returns ground truth.

**Local bring-up (viam-server):**

```bash
./scripts/run_local_sim.sh          # creates venv if needed, serves on :8081 (--no-tls)
# BIND=:8082 ./scripts/run_local_sim.sh
# ./scripts/run_local_sim.sh --print   # write resolved config only
```

Uses [`sample_configs/local_sim.json`](sample_configs/local_sim.json) (rewrites `executable_path` + `maps_dir` to absolute paths). Resources: `sim-base`, `slam`, `nav`, `nav-view`.

**Point nav-stack-ui at it** (fully local, no cloud/API keys):

```bash
# in nav-stack-ui/.env
VITE_HOST=http://localhost:8081
VITE_CAMERA_NAME=nav-view
VITE_SLAM_SERVICE=slam
VITE_NAV_SERVICE=nav
VITE_BASE_NAME=sim-base
```

Then `npm run dev` in nav-stack-ui. Teleop `sim-base` to map, navigate with `nav`, reset with DoCommand `{"command":"reset"}` on `sim-base`.

### Visualizing what nav is planning (nav-camera)

`viam-labs:nav-stack:nav-camera` is a read-only `rdk:component:camera` that renders, as an image you can watch in the Viam app's camera stream, what the navigation service is doing — no external visualizer required. It draws builtin nav's **global costmap** (so you see the inflated cost surface the planner actually reasons over) with these overlays:

- **global plan** (`/plan`) in green — the route to the current goal;
- **plan history** — superseded plans for the current goal, greyed out and faded oldest→faintest, so you can watch how the route changed as the robot replanned (reset on each new goal);
- **local plan** (`/local_plan`) in orange — the controller's short-horizon path;
- **robot pose + footprint** (red arrow + blue polygon) from the `map → base_link` TF;
- **goal marker** (magenta) with a heading tick.

Occupancy colouring: unknown = dark grey, free = light, optional soft inflation = grey→orange gradient, hard `clearance_m` next to walls = amber, lethal = near-black. The camera is workspace: only `clearance_m` around an obstacle is drawn as keep-out. Planning still uses the body+clearance C-space disk (a remaining one-cell gap is room for the robot center). World "up" renders as image up (image-up).

It reads directly from the running navigation service's in-process viz store (found by the `navigation` attribute), so there is no extra process and no round-trip. Because it consumes only builtin nav's standard costmap/plan topics, it works with **any** SLAM backend and with either `navigation` or `navigation-external`.

```json
{
  "name": "nav-view",
  "api": "rdk:component:camera",
  "model": "viam-labs:nav-stack:nav-camera",
  "attributes": {
    "navigation": "nav"
  }
}
```

- `navigation` (**required**) — the name of the `navigation` / `navigation-external` service to visualize. It is also declared as a dependency so it starts first.
- Optional: `max_dim` (longest output edge in px, default `700`), `plan_history_len` (faded trail length, default `8`), `robot_radius_m` (footprint fallback + pose-arrow size, default `0.22`), and per-overlay toggles `show_global_plan` / `show_local_plan` / `show_pose` / `show_footprint` / `show_goal` / `show_history` (all default `true`).

**Windowing** — by default the camera renders the whole map. `window_mode` crops/zooms it:
- `"full"` (default) — the entire occupancy grid.
- `"follow"` — a `window_size_m`-metre **square that tracks the robot** (falls back to the goal, then the grid centre, if there's no pose yet). Best for large maps where the whole grid is too zoomed-out to see the plan. `window_size_m` defaults to `6.0`.
- `"region"` — a fixed map-frame bounding box from `window_min_x` / `window_min_y` / `window_max_x` / `window_max_y` (metres). Best for watching one fixed spot (e.g. a doorway). If any bound is missing it falls back to `"full"`.

```json
{ "navigation": "nav", "window_mode": "follow", "window_size_m": 5.0 }
```

Until a costmap is available, the camera returns a placeholder frame.

`DoCommand`:
- `{"command": "legend"}` — the colour key as a printable string in `legend`, so you can read the map without guessing colours.
- `{"command": "stats"}` (or any other command) — a text summary: whether the bridge/costmap is present, plan point counts, current goal/pose. Handy for verifying without a video stream.

### Watching an explore run (explore-view)

`viam-labs:nav-stack:explore-view` is a read-only `rdk:component:camera` that renders the same image as `nav-camera` (above) with a status panel in the top-left corner for the run of the [explore service](#explore-service-autonomous-mapping-drive):

- **Phase** — `idle`, `waiting_for_pose`, `exploring`, `relocating`, `finishing` or `done`, each in its own colour;
- **Time** — elapsed, plus the budget and a progress bar when `start` was given a `duration_s`;
- **Mapped** — the known area of the SLAM map in m² and its cell count;
- **Fidelity** — keyframes used;
- **Goals** — sent and failed;
- **Frontier** — frontiers still open, and how many were marked unreachable.

```json
{
  "name": "explore-view",
  "api": "rdk:component:camera",
  "model": "viam-labs:nav-stack:explore-view",
  "attributes": {
    "navigation": "navigation",
    "explore": "explore"
  }
}
```

- `navigation` (**required**) — the name of the `navigation` / `navigation-external` service to visualize, as for `nav-camera`.
- `explore` (**required**) — the name of the `explore` service whose `status` fills the panel. Both are declared as dependencies so they start first.
- Optional: `status_timeout_s` (longest wait for the explore service's `status` per image, default `0.5`), and every optional `nav-camera` attribute, with the same defaults: `max_dim`, `plan_history_len`, `robot_radius_m`, the `show_*` toggles and the `window_*` settings.

When the explore service does not answer in time, the panel reads "no explore run" and the rest of the image still renders. Until the navigation service is running, the camera returns a placeholder frame.

`DoCommand`:
- `{"command": "stats"}` — `mapped_m2`, `known_cells`, `grid_shape`, `grid_resolution_m` and the explore service's own `status` (`null` when it did not answer). Any other command returns `{"error": "unknown command"}`; for the colour key, ask a `nav-camera` for its `legend`.

## Workflows

### 1. Make a map

1. Configure the SLAM service with `"mode": "mapping"` (or call `start_mapping`).
2. Drive the base around manually (Viam remote control / SDK). The module only
   takes over the base while navigating, so manual driving and mapping don't
   conflict.
3. Optionally force a pose-graph optimization mid-map (serialize → reload so
   useful after closing a loop that looks bent):
   `do_command({"command": "optimize"})`.
4. Save when done: `do_command({"command": "save_map"})`. With builtin SLAM
   this also checks the whole map for tears in the background and repairs it
   when that is clearly an improvement; see `repair_status`.

### 2. Localize on a saved map

```python
await slam.do_command({"command": "start_localizing", "map": "ground-floor"})
await slam.do_command(
    {"command": "set_initial_pose", "pose": {"x": 0, "y": 0, "theta": 0}}
)
# XY roughly right but heading unknown/wrong? builtin SLAM only self-corrects
# ~±30° of yaw — add refine to run a full-yaw seeded scan match and apply it:
await slam.do_command(
    {
        "command": "set_initial_pose",
        "pose": {"x": 0, "y": 0, "theta": 0},
        "refine": True,
    }
)
```

If the nav-stack map is aligned with the MiR onboard map, seed from the MiR pose instead
(continuous laser matching on the MiR side; nav-stack still needs one `/initialpose` seed):

```python
await slam.do_command(
    {
        "command": "start_localizing",
        "map": "ground-floor",
        "use_mir_pose": True,
    }
)
# or after localizing:
await slam.do_command({"command": "relocalize", "use_mir_pose": True})
```

**Preferred:** match live lidar against the saved nav-stack occupancy map (no MiR map pose):

```python
await slam.do_command({"command": "global_localize"})
# search the whole map when pose is unknown:
await slam.do_command({"command": "global_localize", "full_map": True})
# narrow search around a rough guess (meters):
await slam.do_command(
    {
        "command": "global_localize",
        "pose": {"x": 1.0, "y": 2.0, "theta": 0.0},
        "search_radius_m": 6.0,
    }
)
# preview-only (do not publish /initialpose yet):
await slam.do_command({"command": "global_localize", "apply": False})
```

Returned fields include `pose`, `score`, `candidates_evaluated`, `scan_points_used`,
`in_map_points`, `hit_rate`, `coverage`, `ray_score`, and `ray_mae_m`. `score` is
the fraction of the beams the map could judge that it explains (wall hit +1,
known free cell −0.7); beams ending in unknown or off-grid cells are left out,
so the same pose scores the same next to unexplored space as in a finished
room. `coverage` is the judged fraction of the scan; a low `coverage` or a high
`ray_mae_m` means the match is unreliable. Every scan-match score in the
module (tracking, the mapping paint gate, the spin heading search, loop
detection aside) reads on this scale, and a candidate that judges 5% less of
the scan than the prior is refused, so a pose cannot win by sliding its misses
into unmapped cells.

`get_status` on both services carries `localization_state`: `tracking`,
`degraded` (the pose fits loosely), `lost` (two watchdog cycles could not
place the robot), or `map_mismatch` (a full-map search fits nowhere), with
`since_s`, the last attempt's mode / score / shift, and a `suggested_action`.
A refused goal repeats that line: `not localized (lost for 94 s (ambiguous,
best match 0.31 at 3.3 m / 24 deg); set an initial pose near the robot ...)`.
`slam_diagnostics.heading` counts heading-sensor steps the body could not have
turned (`snaps_rejected`, above 120°/s over one sample) and the net yaw the
scan has corrected since the last seed (`bias_deg_s` once 30 s have passed),
and `yaw_only_applies` counts the heading-only corrections made while driving.

The coarse search grid is sized from the hit tolerance (`hit_radius_cells`):
about 15 cm and 4° on a 5 cm map. Leave `coarse_position_step_m` /
`coarse_yaw_step_deg` unset unless a search must be faster; a coarser grid can
drop the true pose before the fine search sees it. `ambiguous` and
`second_best_score` compare the winner with the best *different place* (over
1 m away or facing over 45° differently), not with a neighbouring sample.

Speed/robustness knobs: `local_yaw_window_deg`, `coarse_position_step_m`,
`coarse_yaw_step_deg`, `max_scan_points`, `min_in_map_points`,
`min_in_map_ratio`, `hit_radius_cells`, `ray_refine_candidates`,
`ray_refine_beams`, `ray_step_m`, `ray_weight`.

`global_localize` stays on the local window when a pose exists. A full-map
search runs only when there is no published pose. `auto_full_map_fallback`
defaults off; `fallback_score_threshold` and `fallback_hit_rate_threshold`
apply only when that fallback is turned on.

When you are roughly in the right place but nav-stack drifted (~2 m), trigger scan-to-map
matching with wider covariance:

```python
await slam.do_command({"command": "relocalize"})
```

### 3. Create and use locations

Full DoCommand reference (all commands, args, aliases):
[`docs/navigation-docommands.md`](docs/navigation-docommands.md).

`nav` is a Motion service — prefer `move_on_map` for map goals (mm / degrees).
DoCommand `navigate_to_point` / locations still use **meters / radians**:

```python
# Save the robot's current spot as "kitchen"
await nav.do_command({"command": "add_location", "name": "kitchen"})
# Or specify a pose (meters / radians, map frame)
await nav.do_command(
    {
        "command": "add_location",
        "name": "dock",
        "pose": {"x": 1.0, "y": 2.0, "theta": 0.0},
    }
)

await nav.do_command({"command": "navigate_to_location", "name": "kitchen"})
await nav.do_command({"command": "navigate_to_point", "x": 3.5, "y": -1.0})
await nav.do_command({"command": "get_status"})
# Preview a path without moving (builtin nav ComputePathToPose). Returns map-frame
# waypoints in meters/radians; also draws on nav-camera if configured:
# await nav.do_command({"command": "plan_to_point", "x": 3.5, "y": -1.0})
# await nav.do_command({"command": "plan_to_location", "name": "kitchen"})
# → {"status": "planned", "feasible": true, "path": [{"x":..., "y":..., "theta":...}, ...],
#    "length_m": ..., "planning_time_s": ...}
# Then run the previewed goal:
# await nav.do_command({"command": "execute_plan"})
# Motion MoveOnMap can also preview: move_on_map(..., extra={"preview": true})
# get_status includes last_cmd_vel plus cmd_vel_history (last ~20 distinct
# body-frame/Viam SetVelocity samples, oldest→newest — survives cancel/stop zeros)
# Plain-English snapshot of what nav is commanding right now (returns immediately):
# await nav.do_command({"command": "describe_motion"})
# → {"summary": "builtin nav navigating (goal 'kitchen' is about 2.5 m ahead and to the
#    right): driving forward at moderate speed while turning hard right for
#    about 3.0 s — closing distance toward the goal, steering toward the goal",
#    "goal_relative": "...", "toward_goal": "...", ...}
# Probe the builtin nav SetVelocity path without navigating:
# await nav.do_command({"command": "test_drive", "vx": 0.5, "angular_z_deg_s": 57.3, "duration_s": 2})
await nav.do_command({"command": "cancel"})

# Suspend/resume: cancel the active goal but remember it (for safety stops).
# resume re-issues navigate/simple-go to the same pose (builtin nav replans from here).
# await nav.do_command({"command": "suspend", "reason": "safety"})
# → {"status": "suspended", "goal": {"x": ..., "y": ..., "theta": ..., "motion": "builtin"}}
# get_status includes suspended + suspended_goal while held
# await nav.do_command({"command": "resume"})
# → {"status": "navigating", "resumed": true, "target": {...}, "execution_id": "..."}
# cancel / stop_plan / a new navigate clears any suspended goal (no resume).
```

Locations CRUD: `add_location`, `get_location`, `list_locations`,
`update_location`, `delete_location` (alias `remove_location`),
`delete_all_locations`.

Routes are ordered lists of location waypoints (same map). CRUD:
`add_route`, `get_route`, `list_routes`, `update_route`, `delete_route`
(alias `remove_route`), `delete_all_routes`; waypoint ops:
`add_waypoint`, `update_waypoint`, `remove_waypoint` /
`delete_waypoint`, `move_waypoint`, `set_waypoints`, `clear_waypoints`,
`list_waypoints`. Drive a saved route (or an inline waypoint list) with
`navigate_route`. See [`docs/navigation-docommands.md`](docs/navigation-docommands.md).

### 4. Define virtual zones

Physical obstacles are avoided automatically. Virtual zones are user-defined:

```python
# A no-go region
await nav.do_command(
    {
        "command": "add_zone",
        "name": "fragile-display",
        "type": "keepout",
        "geometry": {"type": "circle", "center": [4.0, 1.5], "radius": 0.8},
    }
)
# A slow-down region (30% of max speed)
await nav.do_command(
    {
        "command": "add_zone",
        "name": "busy-aisle",
        "type": "speed_limit",
        "speed_pct": 30,
        "geometry": {"type": "polygon", "points": [[0, 0], [2, 0], [2, 3], [0, 3]]},
    }
)
```

Zones CRUD: `add_zone`, `get_zone`, `list_zones`, `update_zone`, `delete_zone`,
`delete_all_zones`. Geometry types: `circle`, `box` (optionally `rotation`),
`polygon`. Locations, zones, and routes are stored per-map. Keepout zones are
obstacles for planning; speed-limit zones scale linear velocity while the robot
is inside them.

### Map management (SLAM service)

`list_maps`, `get_active_map`, `set_active_map`, `rename_map`, `delete_map`,
`export_map`, `import_map` and the transfer commands (see *Moving maps between robots* below),
`clear_map`, `vision_status` (alias `get_vision_status`; camera keyframes,
lost-pose recovery and the person mask — see
`src/semantic/models/README.md`), `clear_obstacles` (alias `erase_obstacles`; paint free space in a
disk — builtin SLAM; args `x`/`y` or `pose`, `radius_m`, optional `save`),
`clear_region` (alias `erase_region`; blank an axis-aligned box and drop
keyframes whose poses fall inside it — builtin SLAM; args `x_min`/`y_min`/
`x_max`/`y_max`, optional `save`; remaps a torn hallway without clearing the
whole map; also via `map_health_auto_clear` on a sustained mature degrading
hotspot near the robot — see `get_status` → `slam_diagnostics.hotspot_heal`),
`start_mapping`, `start_localizing`, `save_map`,
`record_start` / `record_stop` (record what SLAM reads until stopped or the module restarts; see `record`),
`optimize` (alias `optimize_graph`; mapping mode — force pose-graph SPA via
serialize/deserialize reload),
`repair_map` (alias `repair`; builtin, mapping mode — background re-detection
of loops over every saved and new keyframe with looser drift/yaw caps but ≥3
agreeing keyframes per correction; `apply`: `"auto"` (default, only when
confident), `true`/`"force"` (when nothing gets worse), `false`/`"dry_run"`),
`repair_status` (last repair: corrections, before/after `map_health`,
`confident` / `not_confident` reasons, `applied`), `undo_repair` (restore the
files from before the last applied repair and reload them; unsaved mapping
since is dropped), `get_mode`, `get_status`
(SLAM health; optional `probe_sensors: false` to skip a
one-shot lidar/odom read; includes measured `scan_hz` / `lidar_read_hz` over
the last ~2 s plus configured `scan_rate_hz` — with `map_when_still`, expect low
`scan_hz` while driving; builtin `paint` reports
`painting` / `extend_only` / `held_turning` / `held_unmatched` / `held_lidar_odom`
/ `held_pose_in_doubt` (the revisit check has the scan fitting a place meters
away and is yet to confirm it; for 30 s at most)
plus match score and whether the resumed baseline is trusted — while untrusted,
mapping only paints into unknown cells so a torn prior cannot thicken (and
nothing already on it, such as a stray speck, is cleared);
`paint.fit` is the check behind `held_unmatched`: its `score` against its
`pass_mark`. A scan is painted only when its returns land on walls the map
already has. With lidars at more than one height, `rule` is `best_height`:
each height is scored by itself (`heights`, one entry per 25 cm slice) and the
best one decides, because the lidars share one pose — walls lining up at one
height confirm it, and another height that disagrees is seeing something new,
such as furniture that moved. With one height, `rule` is `merged_scan`.
Before a marginal scan is painted the pose is polished by a few centimetres
with that height's score (`paint.fit.polish`: `moved`, `kept`,
`better_fit_farther_away` when the pose matcher has to move it first,
`no_pose_nearby_passes`; `pose_polishes` counts the moves). `match` says
which scan the last pose match used: the merged scan, or one height when the
map explains it clearly better. `paint.held_s` and `paint.travel_m` are the
seconds and meters since a scan last fit the map, 0 while mapping normally.
After 3 s of that the pose is off by more than the tick recovers from (any
heading, or about half a meter), and SLAM searches up to 6 m around it for
where the robot is, each lidar height by itself, every 2 s until a scan is
painted. It moves the live pose only when the search found no second place
nearly as good and the deciding height sits on the walls there much better
than where it was. Then either every other height fits better there too, or
the deciding height passes the paint check there by itself and clearly beats
anything any height scores at the old pose (another height may be seeing
furniture the map does not have, as for painting). The map and
the pose graph are not touched: nothing is painted while held, so they hold
none of the error. `paint.verdict` is the last search's answer: `recovered`,
`no_better_place` (the pose is as good as anywhere nearby, so the room or the
map is what changed), or why a better place was not taken (`ambiguous`,
`weak_fit`, `heights_disagree`); `paint.recover` counts attempts and moves),
`set_initial_pose`,
`global_localize` (lidar scan match against saved map; optional `full_map`,
`search_radius_m`, `apply`, `local_yaw_window_deg`, `max_scan_points`,
`auto_full_map_fallback`; applies only within `min_apply_score` and
`max_apply_ray_mae_m` and, by default for a whole-map search, an unambiguous
peak; a refine that clearly beats a weak starting pose may apply below the
score limit but never below 0.15 or past the ray limit. With lidars at more
than one height, when the merged scan finds nothing those limits accept each
height searches by itself and one they accept is used — `height_search` in the
reply says which. The startup, periodic and lost-and-still checks all go
through this),
`relocalize` (alias `refine_localization`; optional `pose`, `location`),
`revisit_check` / `get_revisit_check` (mapping-mode revisit watchdog cycle on
demand; optional `apply` to force or dry-run the odom correction; optional
`yaw_flip` to take the opposite corridor heading; `flip_yaw_only` to reverse
the current map heading in place when XY is already right).

### Moving maps between robots

A map travels as one bundle, a `.tar.gz` holding `map.pgm`, `map.yaml`,
`metadata.json` (the map's locations, zones and routes), and the pose graph
`keyframes.npz` and height grids `height_bands.npz` saved with that `map.pgm`. Camera keyframes and the last pose
are left out unless asked for: they only suit the same cameras, and the same
robot. The robot's `sensor_calibration.json` never travels. An import is a
one-time copy into a new map, checked before it replaces anything; afterwards
the robot's copy is its own.

**On the robot's disk** (SLAM DoCommands):

- `export_map`: optional `map` (default the active map), `path` (default
  `<maps_dir>/../exports/<map>-<time>.tar.gz`; exports there are removed after a
  day), `include_camera`, `include_pose`. Writes the map as last saved; returns
  `path`, `bytes`, `sha256`, `files`.
- `import_map`: `from` (a bundle, or a map folder, e.g. an older map folder
  copied over), optional `map` (default the bundle's own name), `overwrite`
  (keeps the replaced map as `<map>-before-import-<time>`; the map SLAM is
  running on is never replaced), `keep_pose`. Then `set_active_map` to use it.

**Over the machine connection** (a UI or script; DoCommand messages are
limited in size, so bundles move in base64 pieces of up to 1 MiB):

- Download: `export_map`, then `read_export` with `path` and `offset` (and
  optionally `length`) until `done`. Only files in the exports folder can be
  read.
- Upload: `upload_begin` with the bundle's `bytes` and `sha256` (returns
  `upload_id`), `upload_chunk` with `upload_id`, `offset` and base64 `data` for
  each piece in order (a piece sent again is fine), then `upload_finish` with
  `upload_id` and the `import_map` options; it checks size and hash first.
  `upload_cancel` drops an upload; an upload idle for an hour is dropped too.

**With the Viam registry**: a map can be copied in from an archive package
(`from`) and saved to one (`to`), set per map in the SLAM config:

```json
"maps": [
  { "name": "office",  "from": "${packages.office-map}" },
  { "name": "lab",     "from": "${packages.lab-map}", "to": "lab-map" },
  { "name": "kitchen", "from": "${packages.kitchen-map}", "to": "kitchen-update-map" },
  { "name": "garage",  "to": "garage-map" }
]
```

- `from` is a bundle on the robot, normally the `${packages...}` folder of an
  archive package listed under the machine's (or a fragment's) `packages`;
  upload an exported bundle with `viam packages upload --type archive --path
  office.tar.gz ...`. At configure, each listed map that does not exist on the
  robot yet is copied in. One that exists is left alone, so a newer package
  version never overwrites locations or edits made on the robot; to take a new
  version, delete or rename the robot's copy. If the active map cannot be
  copied, the config fails with the reason.
- `to` is a package name (not a `${packages...}` folder): `"<name>"` in the
  machine's own organization, or `"<org-id>/<name>"`. Every `save_map` of that
  map (explore's final save included) uploads the saved map, without camera
  keyframes or pose, as a new version named after the save time in UTC, in the
  background with the module's own key; `save_map` replies with
  `registry.state`. If the repair that follows a save changes the map, the
  repaired map is uploaded as one more version. The outcome is logged and kept
  in the map's `metadata.json` under `registry` (`package`, `version`,
  `last_error`), which `list_maps` reports. `save_map` with `"to": "<package>"`
  uploads once to any package. The module's key can create package versions but
  not delete them, so old versions stay until someone with an organization key
  removes them.
- A map kept only on the robot needs no entry: every map is saved on the robot
  either way.
- **Without editing the config** (nav-stack-ui's "Store in cloud" checkbox):
  `set_map_registry` with `"enabled": true` keeps the package in the map's own
  `metadata.json` (`save_to`), so every save of that map uploads as if it had
  `to`. The package is `package` if given, else `<machine>-<map>` (for example
  `tracer2a-office`), named once from the machine's name in Viam. Turning it on
  also uploads the map as last saved right away; `"enabled": false` stops
  uploads. `map` defaults to the active map. A map whose `maps` entry has `to`
  is set in the config, and the command refuses to change it. `list_maps` shows
  each map's `save_to` (`package`, and `set_in`: `config` or `map`). An
  imported map does not carry the other robot's `save_to`.
- A change to `maps` alone, such as a new package version changing a `from`
  folder, does not restart SLAM. When a robot saves to the package it copied
  from (`lab` above), pin that package's `version` under `packages` so the robot
  does not download every version it uploads.
- `check_registry_access` reports what the module's key may do with packages
  (`try_create` also creates a throwaway package, which that key may not be
  able to delete).

## Development

```bash
./setup.sh                 # create .venv and install requirements (uv + Python 3.12)
python -m pytest tests/    # pure-Python unit tests
./build.sh                 # package module.tar.gz
```

Geometry/format conversions and map/location/zone stores are unit-tested directly.

### Offline evaluation

Place recognition, lost-pose recovery, mapping and localization can be scored
against ground truth on the LILocBench dataset, with no robot:

```bash
python tools/fetch_lilocbench.py     # once: ~2 GB subset into ~/datasets/lilocbench
python tools/fetch_dinov2_onnx.py && python tools/fetch_yolo_world_onnx.py   # once: model weights, ~140 MB
python tools/eval_vision.py place    # place-recognition recall
python tools/eval_vision.py reloc    # lost-pose recovery, lidar vs camera+lidar
python tools/eval_vision.py mapping  # replay a run through SLAM, score the trajectory
python tools/eval_vision.py tracking # localize in the dataset's map, as the benchmark scores localizers
python tools/eval_vision.py challenge --lost-filter  # find the robot with no initial pose, as the challenge scores it
```

`tracking` follows the benchmark paper's pose-tracking protocol (Trekel et
al., IROS 2025, Table III): the SLAM engine localizes through each public run
in the dataset's own map, from the true first pose and from ten starts drawn
from the paper's spread (0.2 m, 0.2 m, 10°), and every pose is compared with
ground truth in the map frame with no alignment, so its numbers sit next to
the paper's AMCL and other baselines. Each run is scored twice: the SLAM
engine alone (like for like with the paper's localizers), and with the SLAM
service around it as on a robot, so its startup localize (the drawn start is
then the robot's saved last pose) and periodic relocalize watchdog run on the
recording's clock. It needs `lt_changes_dynamics_0` too:
`python tools/fetch_lilocbench.py --sequences lt_changes_dynamics_0`.

`challenge` runs the benchmark's public challenge protocol: from several
start times into each run, with no initial pose, scored in bands from 2 cm /
1° (100) to 20 cm / 10° (10). Fetching with `--challenge-example` adds the
challenge's own AMCL entry, which is scored alongside. `--lost-filter` turns
on the SLAM service's lost filter (a particle filter over the whole map that
finds the robot when it has no pose and hands over to the tracker; on by
default on a robot), and `--lost-filter-camera` lets it ask the camera before
a hand-over. For comparison, `--localizer emcl2` runs an expansion-resetting
particle filter instead of the tracker, `--localizer amcl` an untuned AMCL,
and `--deskew last` removes the robot's motion during each lidar sweep.
`tracking --driving` keeps a navigation goal in flight from 10 s in, as on a
robot sent somewhere: the engine and the service gate corrections differently
then. `--slam KEY=VALUE` sets SLAM options for a run (e.g. `fine_match=false`).

The same experiments run on the office scene of
[OpenLORIS-Scene](https://lifelong-robotic-vision.github.io/dataset/scene)
(Shi et al., ICRA 2020): seven runs of a robot with a 180° Hokuyo lidar in the
same office over several days, with motion-capture ground truth.
`tools/fetch_openloris.py` downloads its bags (9.3 GB, needs
`pip install rosbags`), lays every run out as LILocBench lays one out, and
draws a reference map from `office1-1`; then pass
`--data ~/datasets/openloris --lidars front` and `office1-*` queries. Its
other scenes' ground truth was made by laser SLAM on the same lidar, so they
are not used. `office1-6` and `office1-7` were recorded with scan stamps
about 0.8 s early against odometry and ground truth; the script measures each
run's shift against the map and corrects shifts past 0.25 s, a clock fault
rather than a lidar's delay (`--no-restamp` keeps them as recorded,
`--no-convert` rechecks runs already converted).

For a 3D lidar and wheels that slip there is
[IILABS 3D](https://jorgedfr.github.io/3d_lidar_slam_benchmark_at_iilab/)
(Ribeiro et al., IEEE Access 2025): a mecanum-wheeled robot with a Livox
Mid-360, a Hokuyo 2D lidar, an IMU and wheel odometry, with motion-capture
ground truth in one room. Its runs include driving sideways, deliberate wheel
slip, a 15° ramp, an elevator, and laps that leave the room.
`tools/fetch_iilabs3d.py` lays the Livox runs out as LILocBench lays one out,
with every 3D cloud and the IMU's roll and pitch beside them, and draws two
maps from `nav_a_diff` (see its docstring for the download). Then
`mapping --data ~/datasets/iilabs3d/livox_mid_360 --runs nav_a_omni --map-lidars lidar3d`
maps a run from its 3D lidar (`--map-lidars front`: from the Hokuyo), and
`tracking --data ~/datasets/iilabs3d/livox_mid_360_lidar3d_map --lidars lidar3d`
localizes in the map drawn from the 3D lidar. Outside the motion-capture room
its ground-truth driver repeats the last pose it tracked; those rows are
dropped, so the stretches out of the room are not scored.

A drive recorded on a robot (`record`, or the `record_start` DoCommand) replays the same way.
`python tools/navstack_recording.py <recording folder> ~/datasets/robots` lays
one recording out as a run, each cloud at the time SLAM gave it on the robot
(the driver's capture stamp where there is one), with the odometry and lean
SLAM read, the lidar's mount as SLAM had it, and the robot's SLAM settings in
`navstack_config.json`. The run's reference poses are SLAM's own live poses on
the robot, not ground truth: a replay scored against them shows how far the
replay strays from what the robot did. Copy the folder off the robot first
(`viam machines part cp -r`). To check a map's shape against the real
building, start and end the drive at one marked spot, facing the same way,
and tape-measure a room or two.

Before a SLAM change, run the regression check. It maps `mapping`,
`static_0` and `dynamics_0` (people walking) from scratch, and runs
`tracking` and `challenge` (with the lost filter; the challenge with the
front lidar alone and with both) on `static_0`, `dynamics_0`,
`lt_changes_0` and `lt_changes_dynamics_0` (furniture moved),
in parallel in a few minutes, and exits 1 when a result got worse than the
stored baselines (an error up by more than 0.5 cm and 5%, a run's challenge
score down by more than 2):

```bash
python tools/regress_lilocbench.py            # compare with the baselines
python tools/regress_lilocbench.py --update   # store these results as the baselines
python tools/regress_lilocbench.py --dataset openloris   # the same on OpenLORIS's office runs
```

Tracking runs both as replayed and with a navigation goal in flight.

The baselines are kept next to the dataset, not in this repo. A replay is
deterministic on one machine, so a change in a number is a change in the code.

How long navigation's control loop waits on SLAM is measured by replaying a
run in real time, with SLAM's threads (or its process) running, beside a loop
doing navigation's per-step work at 10 Hz. It reports the gaps between the
loop's steps (on a robot, how long the base runs on its last command), the
step's own time, how much SLAM got done, and the error of the poses navigation
used. `--lidar3d` gives each scan point a column of heights so SLAM does its
per-height work, as for a 3D lidar; `--no-slam` is the control run. Run it on
two checkouts to compare them; real-time runs differ a little from run to run.

```bash
python tools/bench_nav_latency.py --sequence mapping --seconds 200 --speed 3 \
    --lidar3d --heights 96 --keep 1.0 --out result.json
```

Off the robot, install the CPU runtime first with `pip install onnxruntime`;
`requirements-vision.txt` lists only the OpenVINO build. The weights are
fetched by hand here because setup installs nothing for vision (a robot
fetches them itself when vision is enabled). LILocBench is licensed
CC BY-NC-SA 4.0 (non-commercial), OpenLORIS-Scene CC BY-ND 4.0 (no
derived datasets may be distributed) and IILABS 3D CC BY-SA 4.0; none is part
of this repo, nor is anything drawn from them. See
`python tools/eval_vision.py --help` for options, and "Measuring vision
offline" in `src/semantic/models/README.md` for what each mode measures and
the current results.
 
## Scope / notes

- 2D ground-robot navigation. One base per service.
- Differential, crab (four-wheel steering), omnidirectional and car-like
  (Ackermann) kinematics; see "Bases that move sideways" and "Car-like
  (Ackermann) bases" under Navigation service.
- Multi-lidar merging for SLAM assumes roughly coplanar lidars with accurate mount
  transforms; all lidars still contribute to builtin obstacle avoidance
  regardless. Set ``"obstacles_only": true`` on a lidar (e.g. a short-range depth
  camera) to include it in avoidance / local costmap only — it is excluded from
  SLAM scan-matching and map updates.
