# Exit tangency point rule validation

This experiment tests whether the radial line from the object-ball center to the
far-side imaginary exit tangency point predicts a naturally rolling cue ball's final
post-collision rolling direction. Every displayed actual angle comes from pooltool
event data, not from a rendered or hand-estimated trajectory.

## Dependencies

The repository is tested with Python 3.13 and its locked `uv` environment:

```powershell
python -m pip install uv
python -m uv sync --group dev
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux, activate with `source .venv/bin/activate`. The relevant project
dependencies are pooltool, NumPy, pandas, Matplotlib, and Plotly.

## Run

From the repository root, after activating the environment:

```powershell
python experiments/exit_tangency_point_rule_validation/exit_tangency_point_rule_validation.py
python experiments/exit_tangency_point_rule_validation/interactive_visualization.py
```

Equivalent locked commands that do not require activation are:

```powershell
python -m uv run --frozen --no-sync python experiments/exit_tangency_point_rule_validation/exit_tangency_point_rule_validation.py
python -m uv run --frozen --no-sync python experiments/exit_tangency_point_rule_validation/interactive_visualization.py
```

Open `interactive_visualization.html` directly in a browser; it is self-contained and
does not need a web server or the pooltool GUI.

## Generated files

- `results.csv` — 712 measured
  trials plus validation flags and geometry.
- `summary.md` — conclusions and continuous threshold-range estimates derived from the
  CSV.
- `angle_vs_cut_angle.png` — measured natural angles versus exit-rule predictions.
- `error_vs_cut_angle.png` — signed prediction error and ±2°/±5°/±10° references.
- `geometry_domain.png` — construction validity across the full tested domain.
- `interactive_visualization.html` — coordinated exact-trial geometry, error, and
  angle-comparison panels.

## Pooltool API assumptions (version 0.6.0)

- `Ball.create`, `BilliardTableSpecs`, `System`, and headless `simulate` construct and
  run each shot.
- Motion states are integer constants; `constants.rolling == 3`.
- The initial snapshot of the first pair-matched `BALL_BALL` event is the true impact
  state. Collision-final positions are not used for geometry because pooltool adds a
  small post-resolution separation.
- The first later translating rolling cue snapshot—normally the final state of its
  `SLIDING_ROLLING` event—is the measured natural direction.
- `physics.rel_velocity` verifies the cue/cloth contact point has negligible slip.
- The source-level `default_resolver()` is used intentionally to avoid user physics
  configuration, then the requested ball-ball strategy is assigned explicitly. This
  is the one documented internal API assumption.

## Reading the visualization

The solid **Actual natural rolling path** uses the final rolling velocity measured from
pooltool. The dashed **Exit tangency rule prediction** is a translated copy of the
radial `O → P_exit` construction so both directions share the measured roll-start
origin. The original radial construction remains visible separately.

Angles are signed counter-clockwise from the actual incoming velocity. With the chosen
upper-side collision geometry, cue deflections are negative. Error is:

```text
exit_rule_error_deg = wrap(actual angle - predicted angle)
```

`ball_hit_fraction = 1 − sin(achieved_cut_angle)`: a full hit is 1, and a very
thin hit approaches 0.

The Excellent/Usable/Rough/Poor labels are visualization thresholds requested for this
experiment, not universal coaching standards.

## Known limitations

Pooltool is a modeled reference rather than laboratory ground truth. The sweep tests
one mirrored side, two ball-ball model classes, default ball/cloth parameters, and
integer cut angles. Continuous range boundaries in `summary.md` are explicitly
piecewise-linear estimates between those exact samples.
