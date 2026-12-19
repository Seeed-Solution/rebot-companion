# Instructions for AI coding assistants

Use `rebot.Arm` for user programs and `rebot_companion/mcp_server.py` (`rebot-mcp`) for interactive
control. Keep `rebot/` standard-library only and compatible with Python 3.8 on the device (enforced
by CI `stdlib-core` and `tests/test_import_footprint.py`).

Read the relevant sections of the [SDK agent reference](docs/agent_reference.md) before working on
a task. It holds the full procedures, API signatures, capability gates, and error-code table. Paths
in the reference are relative to the repository root unless linked.

## Workflow

1. Before writing an arm program, call `describe_safety` or use `Arm.safety()`. Check capabilities,
   speed and joint limits, the tool, and the workspace. When `hardware.physical_estop` is false,
   explain that only software stops exist and someone must be able to cut power.
2. Explain the intended movements to the user before running the program on the arm. Keep scripts
   short and start from `examples/templates/sort_by_label.py` or `examples/templates/demo_wave.py`.
   Edit only the top-level `CONFIG` unless the user asks for different behavior. Check existing
   poses first; the user can teach poses in the cockpit.
3. Test locally with `armd --follower mock` and `REBOT_HOST=127.0.0.1 uv run python main.py`.
   For a first real run, keep the user at the stop button and start at `speed_scale=0.3`.
4. For device installation follow the [deployment workflow](docs/agent_reference.md#workflow).
   Copy the script to `/userdata/rebot-apps/<name>/main.py`. The runner uses
   `/usr/share/rebot-teleop/python` when the SDK is bundled; otherwise copy `rebot/` alongside
   the script. The project wheel requires Python 3.10 or newer.

## Safety rules

Read the [full safety rules](docs/agent_reference.md#safety-rules) before any motion or calibration.

- Use one controller per arm and `with Arm() as arm:` to park and release control on exit.
  Never take control with `force=True`. Stop on lease loss. Bound every loop, call
  `arm.guard(seconds)` before it and `arm.feed()` on each cycle.
- After torque off the wrist can droop; call `home()` before the first `move_to`. Respect keep-out
  boxes and use `path="joint"` only with a clear swept path. Keep `speed_scale <= 0.5` on first
  real runs (`<= 0.3` near people, bins, or the table) and raise only after a successful run.
- Never clear a fault or E-stop in a script or bypass restrictions. Use `arm.recover()` only for
  faults marked `recoverable: true` (`WATCHDOG_TIMEOUT`, `CONTROL_DEADLINE`, `HANDOVER_UNSETTLED`,
  `J7_FEEDBACK_STALE`). If it refuses, stop and ask the user to inspect the arm and clear the fault
  in the cockpit. Use `arm.stop()` (not `e_stop()`) in normal flow; never loop on recovery.
- Collision guard defaults off and its thresholds are uncalibrated; do not rely on it for safety.
  For a `COLLISION` action failure, call `arm.wait_until_clear()` and retry the step at most once.
  Stop on a second failure or a latched fault.
- Change stored configuration only when requested (`save_pose`, `delete_pose`, `set_keepout`,
  sequences, datasets, guard settings, `joint_tracking`, uploaded policy deletes) and name what
  changes. Gripper calibration requires the user at the arm and confirmation before storing. Pass
  `allow_stale=True` only after the user has verified affected poses or episodes.

## Task reference

- [API cheat sheet](docs/agent_reference.md#api-cheat-sheet) and
  [MCP tools](docs/agent_reference.md#mcp-tools-for-interactive-work): check advertised capabilities
  and camera generation before selecting a planner or grasp feature.
- [Measuring objects](docs/agent_reference.md#measuring-objects): single-view `measure()` is a
  depth estimate with the arm still; `measure_multiview()` moves the arm and takes the lease.
- [Operator PIN](docs/agent_reference.md#operator-pin): use environment credentials only. Never ask
  for a PIN in chat, hard-code it, print it, or commit it. Plain HTTP to a remote host requires
  explicit opt-in; do not loop on failed unlocks.
- [Errors](docs/agent_reference.md#errors): check the code before deciding whether a retry is
  allowed; stop on device restart (`ARMD_RESTARTED`) or unknown motion outcome.
- [Learned policies](docs/agent_reference.md#learned-policies-rebot-policy): test against mock or
  sim first, match training fps/units, limit initial real runs to `--max-seconds` 10–20, pass
  `--i-am-at-the-arm` only after the user confirms presence and power cut access (never in scripts
  or defaults), and keep torch/LeRobot as per-run dependencies.
- [Teach workflow](docs/agent_reference.md#teach-workflow-poses---sequences---run--record---export):
  use stable IDs, inspect `sequence(name)` before a first real run, and stop on any refused step.
- [Simulation & WASM Sandbox](docs/agent_reference.md#simulation--wasm-sandbox-rebot-scene--apiv1sandbox)
  and [sandbox workflow](docs/agent_sandbox_workflow.md): validate packs before upload and delete
  uploaded policies only on user request.

## Checks before finishing

Run `uv run pytest -q` (covers `tests/test_docs_sync.py` and `tests/test_templates_contract.py` for
template `CONFIG`, stdlib-only imports, and bounded-loop AST contracts) plus `uv run ruff check`.
Verify user scripts on mock or an authorized real run within the limits above and state which
environment was tested.
