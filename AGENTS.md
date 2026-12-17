# Instructions for AI coding assistants

This file is for an AI assistant (Claude Code, Cursor, ...) that builds an arm program for a user
with this SDK. The user may have little programming experience: explain what a script will do
before running it on the arm, and keep scripts short.

Two layers:

- `rebot/`: Python standard library only. `rebot.Arm` is the API for user programs.
- `rebot_companion/mcp_server.py` (`rebot-mcp`): MCP tools for interactive control of the same arm.

## Workflow

1. **Teach poses.** Poses are saved in armd on the device. Either the user moves the arm in the web
   cockpit and saves each pose under a name, or, through the MCP server, the user puts the arm at a
   position and the assistant calls `save_pose(name)`. Names: letters, digits, `_`, `-`, up to 64
   characters. Typical names: `scan` (camera looks at the table), `bin_a`, `bin_b` (above each bin),
   `wave_1`..`wave_3`. `list_poses` shows what exists.
2. **Start from a template.** Copy `examples/templates/sort_by_label.py` (vision sorting into bins)
   or `examples/templates/demo_wave.py` (tour of three poses). Edit only the `CONFIG` dict at the
   top unless the user asks for different behaviour.
3. **Run on the PC** against a simulated arm or the real arm:
   - No arm: start armd with `armd --follower mock` and run `REBOT_HOST=127.0.0.1 python3 main.py`.
   - Real arm: `REBOT_HOST=192.168.42.1 python3 main.py` with `speed_scale` 0.3 and the user at the
     stop button. Motions are executed by the arm; stdout shows what the script is doing.
4. **Copy to the device**: `/userdata/rebot-apps/<name>/main.py`. `rebot` targets Python 3.8 there; do not
   `pip install` this project on the device (its wheel requires Python >= 3.10). A rebot-teleop deb built
   with `REBOT_SDK_DIR` ships `rebot/` in `/usr/share/rebot-teleop/python` (on the app runner's
   `PYTHONPATH`); if that directory is missing, copy the `rebot/` folder next to `main.py`. The
   script runs unchanged (without `REBOT_HOST` it uses `127.0.0.1`).
5. **Enable it** (needs rebot-teleop with the app runner). Either in the reCamera console, rebot-teleop
   settings, group "Your Program": `enabled` = `on`, `name` = `<name>`; or start it by hand with
   `/etc/init.d/K92rebot-teleop app-start <name>` (`app-status`, `app-logs 50`, `app-stop`). The
   setting is stored in `/userdata/local/apps/rebot-teleop.config.json` as
   `"app": {"enabled": "on", "name": "<name>"}`. The runner restarts a crashed program with backoff
   (gives up after 10 starts in 5 minutes) and writes `/userdata/rebot-teleop/logs/app-<name>.log`.
   It stops a program with SIGTERM and waits 10 s before SIGKILL; `Arm` turns SIGTERM into
   `SystemExit`, so the `with` block parks the arm and releases control.

## API cheat sheet

```python
from rebot import Arm, ActionFailed, ArmFaultError, RebotError

with Arm() as arm:  # $REBOT_HOST or 127.0.0.1; takes control, torque on
    arm.home()
    arm.move_to_pose("scan", speed_scale=0.3)  # saved pose, joint-space; speed_scale 0.1..1.0
    for d in arm.detect(min_score=0.5):  # label, score, box_norm; best score first
        if arm.grasp(d).holding:  # armd centres on the box, descends, closes, lifts
            arm.place(pose="bin_a", speed_scale=0.3)  # lift, approach, descend, open, retreat
        break
    arm.move_to((0.25, 0.0, 0.15))  # metres, base frame: x forward, y left, z up
    arm.gripper_open()
    arm.gripper_close()  # gripper_close().holding
# leaving the block parks the arm (torque off) and releases control, also after errors and Ctrl+C
```

| Call | Notes |
|---|---|
| `Arm(host, port, enable=True, park_on_exit=True, force=False, obs_hz=10, handle_sigterm=True, operator_token=None, allow_insecure_operator_auth=None, operator_pin=None)` | one `Arm` per program; `operator_token` defaults to `$REBOT_OPERATOR_TOKEN`, `operator_pin` to `$REBOT_OPERATOR_PIN` |
| `unlock(pin=None)` (= `unlock_operator`), `lock()` (= `lock_operator`), `auth_status()` | operator session on armd (see "Operator PIN"); `auth_status()` gives `auth_enforced`, `role`, `expires_in_s` |
| `home()`, `park()` | `park` ends with torque off; the next motion turns it on |
| `move_to(xyz, rpy=None, speed=None, auto_yaw=None, yaw=None, path=None, speed_scale=None)` | straight line; `speed` m/s (default 0.05); `auto_yaw=True` solves yaw on 5-DOF arms; `yaw="outward"` replaces the yaw of `rpy` (or of the current orientation) with atan2(y, x) of `xyz`, keeps roll and pitch, and keeps the yaw outward along the line (capability `yaw_outward`, else `UnsupportedError`); `path="joint"`: armd solves the joints for the target and moves them together like `move_to_pose` (the gripper does not travel in a straight line; swept workspace and keep-out boxes are still checked), speed is `speed_scale` 0.1..1.0 (default 1.0), not `speed` (capability `move_path_joint`, else `UnsupportedError`) |
| `move_relative(dx, dy, dz, frame="base"\|"tool"\|"camera", yaw=None, path=None, speed_scale=None)` | relative move; `yaw="outward"` as in `move_to`, not with `dyaw`; `path="joint"` as in `move_to` |
| `move_joints(positions)` | 7 values in radians |
| `poses()`, `save_pose(name)`, `delete_pose(name)`, `move_to_pose(name, speed_scale)` | capability `poses` |
| `place(pose=None, position=None, rpy=None, approach_height_m=0.08, release=True, retreat=True, speed_scale=1.0)` | exactly one of `pose` / `position`; capability `place` |
| `detect(label=None, pipelines=("yolo",), min_score=0.3)` | list of `Detection` (`label`, `score`, `box_norm`, `instance_id` / `frame_seq` (camera generation; None on an older armd), `center_norm`, `angle_deg`, `angle_conf`, `grasp_width_px`, `obb_corners_norm`, `contour_norm`, `mask_focus`) |
| `grasp(detection, task=None, measure=None, strategy=None, evidence=None, pose_preferences=None, budget_ms=None, generation=None)` | `generation` is `{"instance_id", "frame_seq"}` for a hand-made `box` (a detection carries its own; same on `grasp_dry_run`); `result.holding` is True when an object is held; `task` names a grasp task stored in armd (capability `grasp_tasks`, else `UnsupportedError`) and selects the grasp planner (`top_down` default, or `adaptive` on 6-DOF; check `capabilities["grasp_backends"]`); `measure` forwards a `MultiViewResult` or `measurement_ref` string (capability `grasp_multiview_evidence`); `strategy="adaptive"` selects and executes an adaptive 6-DOF grasp (capability `grasp_select_exec`, else `UnsupportedError`; omitting `strategy` uses the stored `task`'s explicit planner when present, else `top_down`/`"legacy"`, and if both `task` and `strategy` are explicit, armd accepts agreement and returns `INVALID_COMMAND` on conflict; no automatic retries); detection evidence (`contour`, `obb_corners_norm`, `angle_deg`, `angle_conf`, `height_m`) is forwarded when `grasp_backends` is advertised or `strategy="adaptive"` and merged under explicit `evidence`; `pose_preferences` accepts `vertical_weight`, `approach_side`, `preferred_max_tilt_deg`, `hard.max_tilt_deg` |
| `measure(label=None, min_score=0.3)` | single-view depth-model estimate, no motion, no lease: `MeasureResult` (`objects` of `MeasuredObject` with `label`, `score`, `box_norm`, `height_m`, `width_m`, `length_m`, `depth_m`, `why`; `table_fit`, `why`, `raw`); see "Measuring objects" |
| `measure_multiview(label=None, target=None, views=None, baseline_m=0.08, speed_scale=0.3, return_to_start=True, min_score=0.3, motion=None, axes=None, max_height_m=None, pose_refine=None, settle_min_s=None)` | MOVES THE ARM; triangulates from 2..5 views; `motion` `"orbit"` (default) or `"translate"`, `axes` `"x"` or `"xy"`, `max_height_m` 0.05..0.60 m, `pose_refine` `"auto"` / `"aruco"` / `"off"`, `settle_min_s` 0.5..3.0 s (armd default 1.0; see "Measuring objects"): `MultiViewResult` (`objects` with `centroid_m`, `top_z_m`, `height_m`, `width_m`, `length_m`, `yaw_deg`, `n_points`, `reproj_rms_px`, `views_used`; `table_check`, `views`, `why`, `measurement_ref`; from armd 1.5.0 also `timing`, `settle_min_s`, `camera_hold`, `frame_source`, `pose_refine`, `view_timings`, `view_settle_s`, else None; per object from a newer armd `footprint_source`, `footprint_views`, `length_confidence`, `width_confidence`, else None, see "Measuring objects"); capability `measure_multiview`, else `UnsupportedError` |
| `grasp_dry_run(detection, task=None, measure=None, strategy=None, evidence=None, pose_preferences=None, budget_ms=None)` / `grasp_dry_run_detail(...)` | `(reachable, code, message)` without moving or lease (`grasp_dry_run_detail` returns the full reply dict); omitting `strategy` uses the stored `task`'s explicit planner when present (else `top_down`/`"legacy"`), and when both `task` and `strategy` are explicit, armd accepts agreement and returns `INVALID_COMMAND` on conflict; `measure` forwards `measurement_ref` (capability `grasp_multiview_evidence`), and detection evidence is forwarded when `grasp_backends` is advertised or `strategy="adaptive"`; an unsupported planner or vision model/depth gives `(False, "TASK_UNSUPPORTED", reason)`; `strategy="adaptive"` requires capability `grasp_select` (else `UnsupportedError`) and returns `outcome`, `failing_phase`, `pregrasp_mode`, `expected_duration_s`, `selected_candidate`, `margins`, `search` (`search.budget_ms`), `grasp_selection`, `legacy`, and optional server-checked `hint` |
| `grasp_any(label=None, min_score=0.3, max_candidates=5, task=None, strategy=None, evidence=None, pose_preferences=None, budget_ms=None)` | detect, dry-run in order, grasp first reachable; raises `ActionFailed`; with `task` (planner `top_down` / `adaptive`), the first dry-run decides and `TASK_UNSUPPORTED` stops candidate iteration at once; `strategy="adaptive"` requires capabilities `grasp_select` and `grasp_select_exec` |
| `grasp_search(label, poses=None, speed_scale=0.3, min_score=0.3, task=None, max_poses=4, timeout_s=120)`, `grasp_search_dry_run(...)` | search bounded views (current if still, `inspect`, `scan*` or `poses`; `speed_scale` <= 0.5), rank full-view (>2% margin) > score > visit order, revisit + IoU >= 0.5 reacquire, then `grasp()`; returns `GraspSearchResult` (`holding`, `visited`, `winner`, `grasp`, `code`); `grasp_search_dry_run` does no motion (current view only) |
| `gripper_open()`, `gripper_close(grasp=True)`, `gripper_move(fraction)` | 0 closed .. 1 open |
| `gripper_zero_check(store_offset=False, threshold_rad=0.10)` | mechanical zero check; result has `stop_rad`, `offset_rad`, `pass_` (`.passed`) |
| `gripper_calibration()`, `set_gripper_calibration(points, offset_rad=None)` | read calibration (GET); write opening table and/or offset (WS) |
| `state()` | `positions`, `safety_state`, `is_torqued`, `fault`, `action`, `collision` |
| `stop()`, `e_stop()` | stop and hold (not latched; the same `/api/v1/motion/stop` as the cockpit Stop button); latched emergency stop |
| `recover()` | clears only faults armd marks recoverable, then torque on |
| `wait_until_clear(timeout_s=10)` | after `COLLISION`: blocks until the arm has resumed; raises `ArmFaultError` (code `COLLISION`) after repeated collisions; capability `collision_guard` |
| `set_collision_guard(enabled=None, sensitivity=None)`, `collision_guard()` | switch the guard / set `"low"`, `"medium"`, `"high"`; read the configuration; capability `collision_guard` |
| `guard(timeout_s)`, `feed()` | release control if `feed()` is not called for `timeout_s`; call `feed()` once per loop cycle. Time inside `Arm` calls does not count, but a call is not a feed: a loop that only polls `state()` / `detect()` still needs `feed()` |
| `capabilities` | dict of armd capabilities; version 6 has `poses`, `place`, `fault_codes`, `keepout`; version 12 adds `grasp_backends` (`[{name, available, reason}]` for `top_down` and `adaptive`) |
| `sequences()`, `sequence(name_or_id)` | stored sequences `{id, name, description, steps, rev}`; capability `teach` (version 1, `sequences`) |
| `save_sequence(name, steps, description=None, overwrite=False)` | steps from `rebot.teach`: `pose_step(pose, speed_scale=0.3, gripper="keep")`, `gripper_step("open"\|"close"\|"move", fraction)`, `wait_step(s)`, `replay_step(episode_id, speed=1.0, gripper=True)`; pose names are sent as `pose_id`; at most 200 steps |
| `delete_sequence(name_or_id)` | configuration change |
| `run_sequence(name_or_id, repeat=1, record=None, from_step=0, single_step=False, allow_stale=False)` | one armd action for the whole run; returns `SequenceResult` (`ok`, `steps` seen as `{repeat_index, step_index, step_type, phase, t_s}`, `failed_step`); `record={"dataset": ..., "task": ...}` records one episode per repeat; waits up to `2 * expected_duration_s + 5` (no 60 s cap) |
| `with arm.record(dataset=None, task=None) as rec:` | device recording owned by this program; saved on a normal exit (`rec.episode`), discarded on an exception |
| `create_dataset(name, description=None, exist_ok=True)` | create a device dataset; `record()` and `run_sequence(record=...)` into a missing one fail with `DATASET_NOT_FOUND` (an import creates its dataset); a configuration change |
| `episodes(dataset=None, limit=None)`, `datasets()` | recorded episodes (`id`, `dataset`, `task`, `source`, `outcome`, `duration_s`, `stale`, ...) and datasets; capability `teach` (`episodes`) |

Every call blocks until armd reports the result and raises a `RebotError` subclass with `.code` and
`.message` on failure.

## Safety rules

- **Faults.** Never clear a fault or an E-stop in a script. `arm.recover()` is the only allowed
  call: it clears only faults with `recoverable: true` (`WATCHDOG_TIMEOUT`, `CONTROL_DEADLINE`,
  `HANDOVER_UNSETTLED`, `J7_FEEDBACK_STALE`) and raises `ArmFaultError` for anything else. When it raises, the script
  stops and tells the user to check the arm and clear the fault in the web cockpit. Do not retry in
  a loop and do not work around it (for example with `--allow-clear-fault` in the MCP server).
- **Holding after stop or fault.** After a stop or fault the arm keeps holding; torque is cut only by
  an accepted disable at the rest pose (or a thermal trip or process exit).
- **Collision guard** (capability `collision_guard`). With the guard on, contact stops the arm and holds
  it; the arm resumes by itself once the contact is gone, and motion commands are refused with
  `COLLISION_HOLD` meanwhile. The action that was running fails with `COLLISION`. In a program: catch
  `ActionFailed` with `code == "COLLISION"`, call `arm.wait_until_clear()`, retry the step once, and stop
  if it fails again. After repeated trips armd latches a `COLLISION` fault: `arm.recover()` refuses it;
  stop and ask the user to check the workspace and clear the fault in the cockpit. The guard is **off by
  default** and its thresholds are **uncalibrated placeholders** (not measured on a real arm); do not
  rely on it as protection. Switching it on (`set_collision_guard`) is a configuration change: do it only
  when the user asks.
- **Safety description** (capability `safety_describe`). Before writing a program, call the MCP tool
  `describe_safety` (or `Arm.safety()` in a script). Keep speeds within `limits` (`action_speed_max`
  and the joint limits). Never automate recovery of a fault with `recoverable: false`. When
  `hardware.physical_estop` is false, tell the user that the arm has no physical e-stop: only software
  stops exist, so someone must be able to cut power.
- **After torque off.** `park()` or a thermal trip turns torque off and the wrist may droop. Call
  `home()` before the first `move_to` of a program; without it the simulator reported `IK_BRANCH_FLIP`.
- **Off-axis targets on 6-DOF arms.** An `rpy` with yaw 0 at a target beside the x axis (y != 0) can
  leave the arm in a twisted configuration (J1 far from atan2(y, x), wrist turned back); the next
  straight move then fails with `IK_BRANCH_FLIP` (measured on mock armd, B601-DM: yaw 0 at
  (0.18, 0.10, 0.30) ends at J1 68° instead of 29°). Pass `yaw="outward"` to `move_to` for targets the
  gripper should reach pointing away from the base. armd adds `try yaw: "outward"` to `IK_BRANCH_FLIP`
  and `IK_UNREACHABLE` messages when the yaw is more than 15° off atan2(y, x).
- **Large moves between poses.** A straight line between two reachable poses can still be refused with
  `IK_BRANCH_FLIP`, also with `yaw="outward"` (real B601-DM, 2026-11-21: 5 of 96 poses of a camera sweep).
  armd adds `try path: "joint"` when a joint-space move reaches the target. `path="joint"` moves the
  joints together: the gripper path between the poses is a curve, so use it only when nothing is in the
  way and at `speed_scale` <= 0.5 for the first runs.
- **Speed.** Use `speed_scale` <= 0.5 for the first real runs of any new script or pose, 0.3 when
  the arm moves near people, bins or the table. Raise it only after a successful run.
- **SO-ARM101 follower.** Serial `/dev/ttySC0` (`--follower so-arm101` in armd), 6 DOF (5 arm + 1 gripper).
  No gravity compensation, no mechanical zero-check (`gripper_zero_check`), and no physical e-stop (software
  stops only); resting pose is folded `park()`. On 5-DOF arms (`orient_dof=2`), pitch and roll are directly
  controllable while yaw is coupled; pass `auto_yaw=True` to `move_to(xyz, rpy=..., auto_yaw=True)` so armd solves yaw.
- **Always `with Arm() as arm:`.** It parks and releases control on errors, Ctrl+C and SIGTERM. Do not
  call `Arm()` without `with` unless `arm.close()` is guaranteed.
- **Hung loops.** In scripts that loop, call `arm.guard(seconds)` once and `arm.feed()` each cycle.
- **Bounded loops.** Give every loop a maximum number of cycles.
- **Configuration changes.** `save_pose`, `delete_pose` and `set_keepout` change what is stored on the
  device. Do them only when the user asks, and tell the user which names or boxes change.
- **Keep-out boxes** (`get_keepout`, `set_keepout`) mark space the arm must not enter (bins' walls,
  people's area). Motions into a box fail with `WORKSPACE_VIOLATION`.
- Do not use `e_stop()` as part of normal program flow. Do not run two programs on one arm: only one
  client holds control at a time.
- **Stop and E-stop.** `arm.stop()` sends `/api/v1/motion/stop`, the same non-latching stop as the
  cockpit's **Stop** button (keyboard: Escape): the motion, servo stream or action ends (the action with
  `STOPPED`), the arm holds its position with torque on, and the next command runs without clearing
  anything. **E-stop** (cockpit button, keyboard: Space; `arm.e_stop()`) latches; the user clears it in
  the cockpit. Use `stop()` to end a motion in a script, not `e_stop()`.
- **Joint tracking** (profile block `joint_tracking`, `"enabled": false` in the B601-DM kit profile). It
  changes the joint targets armd sends to the motors (position lead against the motors' lag). Never
  enable it or edit the block yourself; that is the user's decision. Before the user enables it on a
  real arm, `scripts/tracking_lead_sim.sh` in rebot-armd must pass with that profile, and the user is
  at the arm for the first run.
- Do not use `force=True` in `Arm(...)`: it takes control from the web cockpit.
- **Sequences** (capability `teach`). A sequence run is one action: a failing step, `stop()`, a
  collision, a fault, an E-stop or a lease loss ends the whole run with that code, also during a wait
  step; armd does not skip a refused step. Before the first real run, read the steps with
  `sequence(name)` and keep every pose step at `speed_scale` <= 0.5 (0.3 near people, bins or the table),
  with the user at the stop button. `save_sequence` and `delete_sequence` change what is stored on the
  device: do them only when the user asks. `run_sequence(..., repeat=n)` is bounded (1..100).
- **Stale data.** Poses and episodes are joint-space data; after a joint zero change armd marks them
  stale and refuses them with `DATA_STALE`. Pass `allow_stale=True` only after the user has checked
  the affected poses or episodes; never set it by default or to get past the error.
- **Recording.** `arm.record()` and `run_sequence(record=...)` own the device recorder; another client
  recording gives `RECORDER_BUSY`. Only the owner can stop a recording (`RECORDER_NOT_OWNER`).
- **Client ids.** The cockpit shows who holds control by client id: `rebot.Arm` uses `rebot-app-<name>`
  when `REBOT_APP_NAME` is set, else `rebot-<pid>`; `rebot-policy` `rebot-policy-<pid>`;
  `rebot-teleop-leader` `rebot-teleop-<pid>`; `rebot-mcp` `rebot-mcp`. The device app runner
  (`rebot-app-run` in rebot-armd) does not export `REBOT_APP_NAME` yet; until it does, programs run
  by it show as `rebot-<pid>`.
- **Gripper calibration** (`rebot-gripper-calib`, `Arm.gripper_zero_check`, `Arm.set_gripper_calibration`) moves the gripper
  and writes armd's stored calibration. Run it only when the user asks and is at the arm; never store without the user's
  confirmation.

## Measuring objects

Two ways to get an object's size and position. Both need the operator session when armd enforces the PIN
(like `detect()`).

- **`arm.measure(label)`: single view, no motion, no lease.** armd runs the detector and the depth model once
  at the current pose, fits the table in that frame (a per-frame table calibration) and measures each
  detection. It is an ESTIMATE of a depth model. On the real arm (B601-DM, 2026-11-21) the per-frame table
  residual median was 4-19 mm and a toy banana's height read 32-54 mm across 6 views. Check it against an
  object of known size before relying on it; prefer `measure_multiview` for accurate sizes. An object armd
  could not measure has sizes None and `why` (for example `no_lens_centre`); `result.why` is the table fit's
  reason. Hold the arm still: armd refuses with `ARM_MOVING` while it moves.
- **`arm.measure_multiview(label)`: several views, the arm moves.** From the current pose (the camera sees the
  object) armd moves slowly to `views` (2..5) view poses up to `baseline_m` (0.03..0.12 m) sideways around
  the object, keeping it in view, and triangulates its points. It uses only the camera intrinsics, the
  hand-eye mount and the arm calibration: no depth model and no depth calibration. `speed_scale` is limited
  to 0.1..0.5 (default 0.3); with `return_to_start=True` (default) the arm returns to the start pose. It is a
  motion: it takes the lease, and the user must be at the arm (stop button, power) for the first runs.
  `target` picks the object (a `Detection` from `detect()`, a box `(x0, y0, x1, y1)` or
  `{"box_norm", "frame_id"}`), default the best detection matching `label`. `motion="orbit"` (default) turns the
  camera about the object; `motion="translate"` keeps its orientation and shifts it parallel to the image.
  `axes="xy"` (default for translate, 3..5 views, default 5) spreads the views over both image axes, so outlines of
  every direction are matched: use it for plain objects without texture. armd refuses a view whose image would cut
  the object (`OUT_OF_FRAME`) and tries a smaller offset. `pose_refine="auto"` (default on a newer armd) corrects each view's camera rotation from the
  table texture and from ArUco markers the camera sees. Replayed on a PC from 8 real-arm debug bundles (B601-DM, toy
  banana on an ArUco sheet, texture only) the height read 32.6-36.7 mm in all 8 runs, against 14.3-41.1 mm and 2
  `TOO_FEW_POINTS` without the refinement; the true height was not measured with a caliper. An ArUco sheet under or
  beside the object gives the refinement marker corners; `pose_refine="aruco"` uses only the markers and fails with
  `MARKERS_UNAVAILABLE` without them. Which motion measures better on the real arm is not yet
  measured.
  At each view pose armd waits `settle_min_s` (default 1.0 s, 0.5..3.0) after the motion, then until the joints
  are still (else `NOT_SETTLED`, up to `settle_min_s` + 2 s), and retries a capture during which a joint moved
  more than 5 mrad (2 mrad with `pose_refine="off"`) up to 3 times, then fails with `MOVED`. A shorter
  `settle_min_s` saves time per view and can cause more retries or `MOVED`; leave it at the default unless the
  user tunes it. armd picks the image source itself (`result.frame_source`: `"gray"`, raw frames from the
  vision service on the device, or `"snapshot"` JPEGs from older or remote providers; no parameter); with gray
  frames it holds the camera gate open for the run, so a capture does not wait for the 1 fps idle rate
  (`result.camera_hold` `"held"`; `"unsupported"` on an older rebot-vision, `"off"` with snapshots). `result.timing` gives the wall-clock phases in ms (`total_ms`,
  `motion_ms`, `settle_ms`, ...), `result.view_timings` the same per view. `result.table_check`
  (`median_abs_mm`, `p90_abs_mm`) compares triangulated table points with the calibrated table plane: a
  self-check of the camera and arm calibration. Results are in the base frame, metres.
  `height_m` is the stereo height. On a newer armd, `footprint_source` says where `length_m`, `width_m`,
  `yaw_deg`, `centroid_m` and `top_z_m` come from: `seg_mask` (segmentation contours of the views), `classical_mask`
  (colour masks of the snapshots), `mixed_mask`, or `stereo_points` (the triangulated points, when the
  silhouettes were missing or did not agree). Length and width are the sides of the minimum-area
  rectangle around the outline: a banana's length along its curve is longer, and for a curved object the
  width is not its thickness. `length_confidence` / `width_confidence` are `medium` or `low`: quality
  grades, not probabilities; measure one object of known size before relying on them.
  Replayed on a PC from 8 recorded real-arm runs (B601-DM, toy banana), the silhouette footprint gave
  length 180.7-193.4 mm and width 62.7-68.4 mm, against 50-154 mm and 31-85 mm from the triangulated
  points; heights did not change. All 8 used `classical_mask` (the recordings have no model contours);
  `seg_mask` is tested on a PC only, not on the device. Accuracy against a ruler: not measured.
  Measured duration (real B601-DM, armd 1.5.0-rc4, 2026-11-22, toy banana centred at the start pose,
  `baseline_m=0.05`, `speed_scale=0.3`; 6 runs, all succeeded, no `MOVED` / `NOT_SETTLED`, no faults):
  orbit 3 views 15.0-15.1 s at `settle_min_s=2.0` and 13.2-15.0 s at 1.0; translate `axes="xy"` 5 views
  24.5 s; orbit 3 views with `pose_refine="aruco"` 16.6 s. Heights 29.5-38.0 mm over the 6 runs; the
  banana's true size was not measured.

```python
with Arm() as arm:
    arm.move_to_pose("scan", speed_scale=0.3)  # the camera sees the object
    for obj in arm.measure("banana").objects:  # estimate; verify before relying on it
        print(obj.label, obj.height_m, obj.why)
    res = arm.measure_multiview("banana", speed_scale=0.3)  # the arm moves around the object
    for obj in res.objects:
        print(obj.label, obj.height_m, obj.centroid_m, obj.n_points)
```

## Operator PIN

rebot-armd 1.4.1 (rc10 and later) can enforce an operator PIN. Operator-only calls are then refused
until the program unlocks: `detect()` (detection trigger), `measure()` / `measure_multiview()`, `save_pose` / `delete_pose`,
sequence saves and deletes, keep-out, collision guard and gripper calibration writes, recording,
episode import, and clearing a latched E-stop. `auth_status()["auth_enforced"]` says whether this armd
enforces it.

- The PIN is set on the device: reCamera console, rebot-teleop settings, group **Operator Access**.
  On a real arm, armd started without a configured PIN generates one and writes it to
  `/userdata/rebot-teleop/operator.pin`. `armd --follower mock` / `sim` enforce a PIN only when given
  `--operator-pin`.
- Scripts read it from the environment: `REBOT_OPERATOR_PIN=<pin> python3 main.py`. `Arm()` picks it up
  and unlocks on the first operator-only call, again once when the session expired (default 1800 s).
  The token stays in memory and is never logged. `lock()` ends the session; a PIN given only to
  `unlock(pin)` is then forgotten, a configured `operator_pin` / `REBOT_OPERATOR_PIN` keeps unlocking on demand.
- Instead of the PIN, a program can be given an operator token (`REBOT_OPERATOR_TOKEN`, or
  `Arm(operator_token=...)`); `ArmdClient.unlock_operator(pin)` returns one. Token and PIN share one session:
  with a PIN, an expired or revoked token is renewed by one unlock.
- Credentials are not sent over plain `http://` to another host: a PC driving the arm at
  `http://192.168.42.1` gets `INSECURE_TRANSPORT` until it sets `REBOT_ALLOW_INSECURE_OPERATOR_AUTH=1`
  (or `Arm(allow_insecure_operator_auth=True)`; `rebot-mcp --allow-insecure-auth`). The link carries the PIN
  and token unencrypted. Programs on the device use `127.0.0.1` and need no opt-in.
- Never write the PIN into a script, a `CONFIG` dict or a committed file, and do not print it.
- Without a token or PIN those calls raise `OperatorRequired` (code `OPERATOR_REQUIRED`, a subclass of
  `ArmCommandRejected`); the message names the call. Tell the user to set `REBOT_OPERATOR_PIN`, or to do
  that step in the web cockpit.
- For the device app runner, the PIN goes into the program's environment, not into `main.py`
  (how the app runner passes it: needs checking on the device).

## Errors

| Code | Meaning | What to do |
|---|---|---|
| `NOT_HOLDING` | grasp closed on nothing; adaptive grasp withdraws with jaws closed and does not retry automatically | open the gripper (legacy) or check the scene, scan again, continue; count it |
| `DROPPED` | object slipped from the gripper after lift (no automatic retry) | check the scene and grip width/payload before scanning again |
| `TARGET_LOST` | the object disappeared during the grasp | same as `NOT_HOLDING` |
| `TARGET_DISPLACED` | target moved, rotated, or became ambiguous before adaptive insertion | re-detect and retry once when the scene is steady |
| `LIFT_TORQUE` | candidate exceeds derated joint holding torque along separation or lift (`raw["failing_phase"]`, optional checked `hint`) | reduce payload, move the object closer, or follow a server-checked `hint` (e.g. legacy grasp or relaxed `pose_preferences`) |
| `INSUFFICIENT_EVIDENCE` | adaptive grasp lacks enough geometry or payload evidence (`contour`, `obb_corners_norm`, `height_m`, `payload_kg`) to clear safety checks | supply missing `evidence` or measure the object first |
| `BUDGET_EXHAUSTED` | adaptive search hit `budget_ms` before finishing checks | increase `budget_ms` or narrow `pose_preferences` |
| `IK_UNREACHABLE` | target out of reach | move the object or the pose closer; do not loop on the same target. When the message says `try yaw: "outward"`, retry once with `move_to(..., yaw="outward")` (MCP: `yaw_outward=true`) |
| `IK_BRANCH_FLIP` | the straight line to the target needs a joint jump | use `yaw="outward"` or `path="joint"`: when the message says `try yaw: "outward"`, retry once with `move_to(..., yaw="outward")` (MCP: `yaw_outward=true`); when it says `try path: "joint"`, retry once with `move_to(..., path="joint", speed_scale=0.3)` (MCP: `path="joint"`); the gripper then does not move in a straight line, so keep the space between start and target clear. Otherwise move the target closer; do not loop on the same target |
| `WORKSPACE_VIOLATION` | target outside the workspace or inside a keep-out box | change the target or the box |
| `TASK_UNSUPPORTED` | this arm cannot serve the task's grasp planner (e.g. `adaptive` on 5-DOF; check `capabilities["grasp_backends"]`) or the loaded vision model/depth cannot serve the task | pick a task with an available planner (such as `top_down`), load the required model, or omit `task`; do not retry the same task |
| `TARGET_NOT_FOUND`, `TARGET_AMBIGUOUS`, `SEARCH_REQUIRED` | `grasp_search` found no matching object in any view, could not uniquely reacquire the winner (0 or >1 boxes with IoU >= 0.5), or `grasp_search_dry_run` requires moving through planned views | check scene/scan poses for `TARGET_NOT_FOUND`, separate duplicate objects or re-scan for `TARGET_AMBIGUOUS`, or run `grasp_search` for `SEARCH_REQUIRED` |
| `CAMERA_GENERATION_REQUIRED` | armd with camera orientation support got a box without the camera generation | use a `Detection` from `arm.detect()` (it carries `instance_id` and `frame_seq`; the SDK sends them as `generation` at the body root); a hand-made box needs `arm.grasp("cup", box=..., generation={"instance_id": ..., "frame_seq": ...})` (same for `grasp_dry_run`, and `target={..., "generation": {...}}` for `measure_multiview`) with the values of the detection it came from; MCP: pass `instance_id` and `frame_seq` from `detect`; update rebot if the detection has none |
| `CAMERA_GENERATION_CHANGED` | the camera restarted or turned after the detection the box came from | run `arm.detect()` again and use the new detection; do not reuse old boxes |
| `CALIBRATION_ORIENTATION_MISMATCH` | the stored calibration was made with another camera image orientation (0 or 180 degrees) than the camera now delivers (`calibration_rotation`, `image_rotation` in `raw`) | stop; the user sets the camera orientation back or recalibrates in the web cockpit |
| `POSE_NOT_FOUND` | pose name not saved | `list_poses`; teach the pose |
| `TRACKING_STALL` | the arm did not follow, possibly blocked | stop, ask the user to check the scene |
| `PLACE_TIMEOUT`, `GRASP_TIMEOUT`, `GRIPPER_TIMEOUT`, `MOTION_TIMEOUT` | action did not finish | stop; check the scene before retrying |
| `MOTION_BUSY` | another motion is running | `stop()`, then retry |
| `NOT_ARMED` | torque is off | `enable()` (the `Arm` methods do this themselves after a park) |
| `UNSUPPORTED` | armd lacks the capability | tell the user to update rebot-armd on the device |
| `EXECUTOR_UNSUPPORTED` | this maintenance operation (`set_joint_zero_offsets` / `set_motor_zero`) is unavailable on the RT executor in this armd version | do not retry — check the armd API documentation or use the web cockpit |
| `WATCHDOG_TIMEOUT`, `CONTROL_DEADLINE`, `HANDOVER_UNSETTLED` | recoverable faults | `arm.recover()`, then continue |
| `J7_FEEDBACK_STALE` | the position-force gripper (J7) feedback went stale; armd freezes J7 at its last fresh position and refuses new gripper targets meanwhile (recoverable) | `arm.recover()` once J7 feedback is fresh again (≤100 ms); retry the gripper step once |
| `COLLISION` (action failed) | the guard stopped the arm on contact; it resumes by itself | `arm.wait_until_clear()`, retry the step once; stop if it happens again |
| `COLLISION_HOLD` (command rejected) | the arm is holding after a collision | `arm.wait_until_clear()`, then send the command again |
| `COLLISION` (fault, `ArmFaultError`) | repeated collisions latched a fault; not recoverable | stop; the user checks the workspace and clears it in the cockpit |
| `TORQUE_LIMIT` | a joint pushed against an obstacle or a stop; the arm holds slightly backed off | stop; check the workspace, then `park()` or move away; do not repeat the same move |
| `FOLLOWING_ERROR` | arm could not follow the command; the only collision indicator when the guard is off | stop; the user checks the arm and clears it in the cockpit |
| `ESTOP`, `ESTOP_ACTIVE`, `THERMAL_TRIP`, `BUS_LOSS`, `JOINT_LIMIT`, other fault codes | not recoverable | stop; the user clears it in the cockpit |
| `TORQUE_OFF_WOULD_DROP` | in Fault / E-stop / stopped states, torque off is allowed only at the rest pose (fresh position evidence, K=3 samples); the arm stays torqued and held | move it to rest (or have the user do it in the cockpit), then disable again; never retry in a loop |
| `ENABLE_FAILED` | an enable failed part-way; armd does not roll back by cutting torque and holds every joint at its measured position (not recoverable) | stop; have the user inspect the arm and clear it in the cockpit |
| `CAN_TX_STALLED` | holds or commands could not reach the CAN bus for several ticks (a real TX backlog or errors); not recoverable | stop; check CAN wiring/power |
| `LEASE_BUSY`, `LEASE_LOST`, `NO_LEASE` | another client (the cockpit) holds or took control | ask the user to release control in the cockpit |
| `GuardTimeout` | the script stopped calling `feed()` and control was released | fix the loop, restart the script |
| `CONNECTION` | armd not reachable | check `REBOT_HOST` and that armd is running |
| `OPERATOR_REQUIRED` | armd enforces operator unlock and no PIN is known (or it was refused after an unlock) | set `REBOT_OPERATOR_PIN` (see "Operator PIN"); do not hard-code it |
| `INSECURE_TRANSPORT` | a PIN or token would go over plain `http://` to a non-loopback host | on a PC driving `192.168.42.1`: `REBOT_ALLOW_INSECURE_OPERATOR_AUTH=1` (see "Operator PIN"); on the device use `127.0.0.1` |
| `POLICY_REVISION_MISMATCH` | another client changed the same stored configuration (poses, keep-out, collision guard, gripper calibration, sequences) twice while this write was retried | read the current state again (`list_poses`, ...) and decide with the user; do not loop |
| `CONFIG_BUSY` | another configuration write or a reconciliation is in progress | read the state again and retry later; do not loop |
| `INVALID_PIN`, `RATE_LIMITED` | the PIN was wrong; repeated failures make armd wait up to 30 s | ask the user to check the PIN; do not loop |
| `SEQUENCE_NOT_FOUND` | no sequence with that name or id | `sequences()`; create it in the cockpit or with `save_sequence` when the user asks |
| `SEQUENCE_REF_MISSING` | a step references a pose or episode that does not exist (`raw["step"]`) | teach the pose / record the episode, or fix the step |
| `SEQUENCE_CONFLICT` | the sequence changed since it was read (`rev`) | read it again with `sequence(name)`, then save |
| `IN_USE` | a pose or episode is referenced by a sequence (`raw["sequences"]`) | remove the step from those sequences first |
| `DATA_STALE` | a pose or episode was taught before the joint zero changed | the user checks it in the cockpit; then `allow_stale=True` or teach it again |
| `CALIBRATION_CHANGED` | calibration or workspace changed during a sequence run or mid-grasp | stop; check the arm with the user, then start again |
| `PLAN_STALE` | the start of a prepared motion changed before install, or workspace/grasp/arm state changed after planning (or during a sequence run) | re-issue the command (for a sequence run or mid-grasp abort: check the arm and scene first, then start again) |
| `RECORDER_BUSY` | another client is recording (`raw["owner"]`) | ask the user to stop that recording |
| `DATASET_NOT_FOUND` | `record()` / `run_sequence(record=...)` into a dataset that does not exist | `arm.create_dataset(name)` when the user asks, or record into `default` |
| `RECORDER_NOT_OWNER` | this client did not start the recording | stop it from the client that started it |
| `IMPORT_INVALID` | armd refused an imported episode (`raw["reason"]`: joint names/order, units, limits, length, joint zero) | fix the dataset (`rebot-dataset push --units`, joint names) |
| `ARM_MOVING` (`measure`) | the arm moved during a single-view measurement | wait until the motion has finished, then measure again |
| `DETECTION_UNAVAILABLE` (`measure`) | the vision provider did not answer | check the camera and detector, then retry once |
| `TARGET_LOST` (`measure_multiview`) | the object left the view at a view pose | start where the whole object is in view, or use a smaller `baseline_m` |
| `TOO_FEW_POINTS` (`measure_multiview`) | too few points on the object to triangulate | light the object evenly, use `motion="translate"` (axes `xy`), more `views` or a larger `baseline_m`; a plain object as bright as the table cannot be measured |
| `NOT_SETTLED` (`measure_multiview`) | the arm did not come to rest at a view pose within `settle_min_s` + 2 s | the arm ends where it is; check that nothing touches the arm, then start again; do not loop |
| `MOVED` (`measure_multiview`) | a joint moved more than the limit during every capture try of a view | the arm ends where it is; start again, at the default `settle_min_s` if it was lowered; do not loop |
| `STALE_TELEMETRY` (`measure_multiview`) | joint feedback did not refresh during a capture | stop; check the arm's connection (CAN / serial) with the user |
| `MARKERS_UNAVAILABLE` (`measure_multiview`) | `pose_refine="aruco"` and a view saw too few ArUco markers | put the ArUco sheet in view, or use `pose_refine="auto"` |
| `OUT_OF_FRAME` (`measure_multiview`) | every offset of a view would move the object out of the image | start with the object nearer the image centre or use a smaller `baseline_m` |
| `IK_UNREACHABLE`, `WORKSPACE_VIOLATION` (`measure_multiview`) | a view pose is out of reach, outside the workspace or in a keep-out box | start closer to the object or use a smaller `baseline_m`; do not loop |
| `FEEDBACK_SLOW` (`measure_multiview`) | too few fresh joint-feedback updates arrived within the settle window to confirm the arm is still | stop; check CAN/arm power and connections, then retry once after the arm reports fresh state |
| `CALIBRATION_OBSTRUCTED` (`gripper_calibrate`) | a calibration stroke stopped short, stalled, hit the torque cap, moved too slowly, or exceeded the free-motion torque limit; the stored baseline is unchanged | empty the jaws and clear any obstruction, then run again with the user at the arm |
| `POLICY_TOO_SLOW` | armd refused a live policy start: inference is slower than the requested fps | use a smaller model or a lower fps; the message gives the highest fps the model holds |
| `MOTOR_TIMEOUT_UNSET` | a motor lost power and its TIMEOUT watchdog register reads 0; armd refused enable without sending any torque frame | follow the repair text in the error (power-cycle check, restart armd so it restores TIMEOUT at rest); do not retry enable in a loop |
| `ARMD_RESTARTED` | armd restarted (device reboot or service restart) since this program connected | check the arm in the cockpit, then restart the program; do not loop |

## MCP tools for interactive work

`rebot-mcp` exposes 42 tools by default (up to 45 with `--allow-clear-fault` and `--allow-safety-config`;
18 lease-free tools in `--read-only`): `get_state`, `snapshot`, `snapshot_annotated`, `detect`,
`grasp_dry_run`, `measure_objects`, `measure_objects_multiview`, `move_to`,
`move_relative`, `gripper`, `home`, `park`, `stop`, `e_stop`, `enable`, `take_control`,
`release_control`, `list_poses`, `save_pose`, `move_to_pose`, `place`, `get_keepout`,
`recover`, `collision_guard_status`, `describe_safety`, `motor_scan`, `sandbox_catalog`,
`sandbox_status`, `upload_sandbox_pack`, `upload_scene_pack`, `upload_tool_pack`, `activate_sandbox`,
`real2sim_scan_asset`, `real2sim_build_scene`, `real2sim_inspect_bundle`, `real2sim_verify_scene`,
`list_sequences`, `run_sequence`, `list_episodes`, `policy_runtime_status`, `run_onboard_policy` (modes
`shadow` / `live_sim` only) and `stop_onboard_policy` (`set_keepout` and `set_collision_guard` are disabled
by default and require `--allow-safety-config`; `clear_fault` requires `--allow-clear-fault`). `move_to` takes `yaw_outward=true` (as `yaw="outward"` in `Arm.move_to`).
`measure_objects` is the single-view estimate (as `Arm.measure`; no lease, also in `--read-only`, like
`detect`); `measure_objects_multiview` moves the arm (as `Arm.measure_multiview`; lease and the same
sim/real-arm guard as `move_to`; `motion`, `axes`, `pose_refine` and `settle_min_s` as in the SDK).
`stop` is the same non-latching stop as `Arm.stop()`. `get_state.collision` shows a collision
stop in progress. With an operator PIN on armd, the server gets it from `--operator-pin` or
`$REBOT_OPERATOR_PIN` (or a token from `--operator-token` / `$REBOT_OPERATOR_TOKEN`); no tool unlocks or
shows it, and without it operator-only tools return `OPERATOR_REQUIRED`. Never ask the user for the PIN in
the chat. Against an arm at `192.168.42.1` over plain `http://` the server also needs
`--allow-insecure-auth`. Use them to find positions and test steps; put the final behaviour in a script so
it runs without the assistant. Tools needing a newer armd return `UNSUPPORTED`.

## Learned policies (`rebot-policy`)

`rebot-policy` (extra `policy`, README "Run a learned policy") streams a LeRobot policy's joint
targets to armd as servo frames; the scripted policies `replay:<dataset root>:<episode>` and
`sine:<joint>:<amp>:<period>` need no torch. torch and lerobot are not project dependencies: add them
per run (`uv run --python 3.12 --extra policy --with 'lerobot[dataset]>=0.6.1,<0.8' rebot-policy ...`);
do not add them to `pyproject.toml`.

- Test a new policy or dataset first against `armd --follower mock` (or `sim`), then on the real arm
  with `--max-seconds` 10..20 and the user at the arm.
- `--i-am-at-the-arm` is required when armd drives a real arm. Pass it only after the user confirms
  they are next to the arm and can cut power; do not add it to scripts or defaults.
- Use `--fps` equal to the training dataset's fps. The runner clips targets to armd's servo lead
  and stops on faults, collision holds, blocked holds, lease loss and servo rejections; it never
  clears a fault. Read the stop reason and park result in its summary before running again.
- `--unit-mode so101_norm` in `rebot-record` records normalized dataset values (`[-100, 100]` for arm joints,
  `[0, 100]` for gripper). In `rebot-policy`, `--action-units` and `--state-units` (default `auto`) read `info.json`
  `unit_mode` and convert to/from armd radians; pass `--override-unit-mode` to force explicit unit modes when they conflict with policy metadata.
- `rebot-teleop-leader` streams USB Feetech STS3215 leader arm positions (USB serial) to armd's WebSocket
  servo stream with initial alignment guard and quintic ramp-in.
- Unified ONNX policies (`rebot-onnx-policy/v1`, directory with `policy.json` + `model.onnx`) run on
  real hardware / RK and `armd --follower sim` via `rebot-policy --policy onnx:<dir>` (needs only
  `--extra onnx`, zero torch/lerobot) and inside the browser `WASM_SIM` sandbox via
  `onnxruntime-web`. On SO-ARM101, `rebot-onnx-policy/v1` packages require `"unit_mode"` in
  `policy.json` (while browser WASM defaults missing `unit_mode` to `"rad"`), or explicit
  `--action-units`/`--state-units` with `--override-unit-mode`.
- Action chunking in `policy.json`: optional `"chunking"` object with `chunk_size` (int `1..=128`,
  `chunk_size * action_dim <= 1024`), `replan_every` (int `1..=chunk_size`, default `chunk_size`),
  and optional `temporal_ensemble_k` (finite `f32` in `0.0..=100.0`). When `chunk_size > 1`, the
  open-loop horizon `replan_every * (1000 / fps)` must be `<= 1000 ms` (checked at manifest parse
  when `fps` is declared, at export, and at `rebot-policy` start against effective `--fps`;
  `chunk_size == 1` is exempt). The model output must be flattened `[1, chunk_size * action_dim]`
  (or `[chunk_size * action_dim]` in `outputs.action.shape`; unflattened `[K, D]` and `[1, K, D]`
  are rejected). `rebot-policy` routes both single-step (`chunk_size == 1`) and chunked
  (`chunk_size > 1`) manifest policies through off-lock `plan_chunk_step` and a single
  `commit_gate(now)` right before publishing using one monotonic clock read: selects
  `commit_period = floor((now - origin) / period)`, skips already-committed/passed/missing slots
  (`chunk_size > 1`), enforces source-age bounds
  (`max_policy_input_age_ms(fps) = clamp(round(2000/fps), 50, 200)` ms fresh, `+ replan_every * period`
  cached; same horizon offset for vision/embedding deadlines), matches detector target identity by
  track ID or label + box `IoU >= 0.5` (no `frame_id`), drops the ring and replans on the next period
  on expiry or provenance mismatch, and clears the ring on stop/E-stop, fault, lease/epoch/mode
  change, or vision hold/stop. PC differences vs armd: PC camera streams do not carry detector
  `model_generation`, stop/lease events come from the SDK session, and `rebot-policy` does not enforce
  armd's onboard `4 MiB` / `8 MiB + 4 KiB` pack byte caps. Without `"chunking"`, single-step behaviour
  is unchanged.
  `rebot-policy-export` accepts `--chunk-size`, `--replan-every`, and `--temporal-ensemble-k`
  (`export_onnx_policy_package(..., chunking=...)`).
- On-board policy telemetry (newer armd): the start ACK gives `PolicyHandle.warmup_infer_us` `{p50, max, n}` (µs) and,
  in shadow mode, `too_slow`; the policy action gives `policy_stats` `{steps, overruns, skipped, infer_us: {p50, p99,
  max}, period_us, residual_enabled}` (`ActionStatus.policy_stats`, MCP `policy_runtime_status` / `run_onboard_policy`;
  `residual_enabled` defaults to `False`). `overruns` counts ticks whose inference took longer than `period_us`; when
  they grow, lower the fps or use a smaller model. All are None on an older armd.
- Residual RL packages (`residual` block in `policy.json`): joint-space only (`action_space: "joint_positions"`,
  `chunk_size == 1`) with two `.rmlp` files (base + residual). Required keys: `model_file` (safe relative path,
  non-alias of base or `policy.json`), `scale` (finite `f32 >= 0`, scalar or `action_dim` list), `max_residual`
  (finite `f32 > 0`, scalar or `action_dim` list), `input_includes_base_action` (bool), and optional output-only
  `normalization` (`action_mean`, `action_std`). Combined RMLP budget: hard cap 2M params / 4M MACs (`POLICY_TOO_LARGE`),
  warning above the 100k params / 100k MACs SG2002 launch ceiling. Package via
  `rebot-scene export-rmlp <dir> --residual <onnx|rmlp> --scale <v> --max-residual <v> [--input-includes-base-action]`
  (`export_residual_rmlp_for_policy_dir`). Release-gate digest hashes 3 entries in order `policy.json` -> base ->
  residual (2-entry digest unchanged for non-residual packages). Runtime evaluates
  `base + clamp(scale * residual, -max_residual, +max_residual)` in `f32` (always runs residual even when `scale == 0`,
  checks finiteness before clamp, stops with `NON_FINITE`).

## Teach workflow: poses -> sequences -> run / record -> export

Needs armd capability `teach` (version 1). Contract: poses, sequences and episodes reference each other
by stable ids; names are for display.

1. **Poses.** Teach them as above (`save_pose`, cockpit). Each pose has an `id` (`poses()`).
2. **Sequences.** Build steps with `rebot.teach` and store them when the user asks:
   `arm.save_sequence("pick_demo", [pose_step("scan", 0.3), gripper_step("open"), wait_step(1.0),
   pose_step("bin_a", 0.3)])`. Replay steps (`replay_step(episode_id)`) play back a recorded episode.
3. **Run.** `arm.run_sequence("pick_demo")` (first runs at `speed_scale` <= 0.5, user at the arm);
   `from_step` / `single_step=True` test one step. On failure `ActionFailed.result.failed_step` names the step.
4. **Record.** `arm.create_dataset("pick")` once (when the user asks), then
   `with arm.record(dataset="pick", task="pick the cup"):` around scripted motions, or
   `arm.run_sequence(..., repeat=10, record={"dataset": "pick", "task": "pick the cup"})` (one episode per
   repeat; an aborted repeat is discarded). The device stores measured samples (no video).
5. **Export / push** (PC, `--extra record`, no lerobot needed):
   `rebot-dataset export --host 192.168.42.1 --dataset pick --out ./pick_v1 --fps 30` writes a LeRobot v3.0
   dataset (state/action, rad, linear resampling; a sample gap > 2 frames splits the episode, `--on-gap refuse`
   stops) with `meta/rebot.json` provenance (episode ids, joint zero, profile, armd version).
   `rebot-dataset push --host 192.168.42.1 --dataset-dir ./pick_v1 --episodes 0,2` converts a PC dataset's
   episodes to rad in armd joint order (`info.json` `unit_mode`: `rad`, `deg`, `so101_norm`) and imports them;
   armd validates them (`IMPORT_INVALID`). `--dry-run` checks without sending. With an operator PIN on armd,
   the import needs `REBOT_OPERATOR_PIN` / `--operator-pin` (or a token), plus `--allow-insecure-auth` over
   `http://192.168.42.1` (see "Operator PIN").

## Simulation & WASM Sandbox (`rebot-scene` / `/api/v1/sandbox/*`)

See [`docs/agent_sandbox_workflow.md`](docs/agent_sandbox_workflow.md). Quick commands for
non-realtime training (`SimEnv`), built-in `pcb_suction`, custom packs, and browser preview:

- Scaffold/validate: `rebot-scene init <dir> --kind scene|tool|policy`, `rebot-scene validate <dir>`. A policy
  scaffold needs the arm's joint names for `policy.json`: `--host <armd>` reads them from armd, or
  `--joint-names j1,j2,...` in armd's order; armd refuses a policy without them.
- Upload & activate on `armd`: `rebot-scene upload <dir>` (`POST /api/v1/sandbox/{scenes,tools,policies}`),
  `rebot-scene activate --mode wasm|sim|none [--scene pcb_suction --tool suction --policy <id>]`,
  `rebot-scene status`. Browser sandbox runs on `?sim=wasm` (or active `mode="wasm"`) via
  `mujoco_wasm.js` + `onnxruntime-web` without Cockpit UI upload forms.
- Delete an uploaded policy: `rebot-scene delete <id> --kind policy` (`ArmdSandboxClient.delete_policy(id)`,
  `DELETE /api/v1/sandbox/policies/{id}`, operator-only). A configuration change: do it only when the user asks
  and name the policy id. armd refuses a policy that is loaded or running with HTTP 409 `POLICY_IN_USE`; rebot-mcp
  has no delete tool.
- On armd with an operator PIN, `upload` / `activate` / `status` / `delete` take `--operator-pin` /
  `--operator-token` (default `$REBOT_OPERATOR_PIN` / `$REBOT_OPERATOR_TOKEN`) and `--allow-insecure-auth`
  (see "Operator PIN").

## Checks before finishing

- `uv run pytest -q` passes when the SDK itself was changed.
- The script ran against `armd --follower mock` or at `speed_scale` <= 0.5 on the real arm.
- The script has `CONFIG` at the top, comments a beginner can follow, no third-party imports, and
  a bounded loop.
