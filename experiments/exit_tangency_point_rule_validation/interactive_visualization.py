"""Generate the standalone interactive exit-rule validation visualization.

The browser receives only validated, precomputed CSV rows.  JavaScript selects and
renders exact trials; it does not simulate pool physics or interpolate measurements.

Run from the repository root with::

    python experiments/exit_tangency_point_rule_validation/interactive_visualization.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
from plotly.offline.offline import get_plotlyjs

EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = EXPERIMENT_DIR / "results.csv"
DEFAULT_OUTPUT_PATH = EXPERIMENT_DIR / "interactive_visualization.html"

REQUIRED_COLUMNS = {
    "cut_angle_deg",
    "achieved_cut_angle_deg",
    "V0",
    "ball_ball_model_name",
    "cue_ball_was_rolling_before_collision",
    "pre_collision_contact_slip_speed",
    "actual_cb_natural_angle_deg",
    "exit_rule_angle_deg",
    "exit_rule_defined",
    "exit_rule_error_deg",
    "absolute_exit_rule_error_deg",
    "accuracy_category",
    "incoming_cb_velocity_x",
    "incoming_cb_velocity_y",
    "actual_cb_final_velocity_x",
    "actual_cb_final_velocity_y",
    "actual_final_roll_start_x",
    "actual_final_roll_start_y",
    "object_ball_center_x",
    "object_ball_center_y",
    "real_collision_cue_center_x",
    "real_collision_cue_center_y",
    "real_collision_contact_point_x",
    "real_collision_contact_point_y",
    "imaginary_exit_cue_center_x",
    "imaginary_exit_cue_center_y",
    "exit_tangency_point_x",
    "exit_tangency_point_y",
    "ball_radius_m",
    "validation_passed",
}

MODEL_LABELS = {
    "frictionless_elastic": "Frictionless elastic (ideal)",
    "frictional_inelastic": "Frictional inelastic (pooltool realistic class)",
}


def _truthy(value: Any) -> bool:
    """Interpret CSV booleans without treating a nonempty string as true."""

    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _number(row: dict[str, Any], column: str) -> float:
    """Return a required finite numeric value with a useful error."""

    try:
        value = float(row[column])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid numeric value in {column!r}: {row.get(column)!r}"
        ) from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value in {column!r}: {value!r}")
    return value


def _unit(x: float, y: float, label: str) -> tuple[float, float]:
    """Normalize a recorded direction for display only."""

    magnitude = math.hypot(x, y)
    if not math.isfinite(magnitude) or magnitude <= 1e-14:
        raise ValueError(f"Cannot display zero-length {label} vector")
    return x / magnitude, y / magnitude


def _wrap_degrees(angle: float) -> float:
    """Wrap an angle to [-180, 180) for an error-arc consistency check."""

    return (angle + 180.0) % 360.0 - 180.0


def _json_value(value: Any) -> Any:
    """Convert pandas/numpy scalars and missing values to strict JSON values."""

    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _display_geometry(row: dict[str, Any]) -> dict[str, Any]:
    """Precompute drawing coordinates from the measured row in Python.

    Positions in the collision view are translated to the object-ball center and
    divided by the measured radius.  This is a rigid coordinate transform, so ball
    radii and all measured spatial relationships remain exact while the construction
    stays readable.  Direction rays use a common local origin that represents the
    recorded start of the cue ball's final rolling phase.
    """

    radius = _number(row, "ball_radius_m")
    if radius <= 0.0:
        raise ValueError(f"ball_radius_m must be positive, got {radius!r}")
    object_x = _number(row, "object_ball_center_x")
    object_y = _number(row, "object_ball_center_y")

    def local(x_column: str, y_column: str) -> list[float]:
        return [
            (_number(row, x_column) - object_x) / radius,
            (_number(row, y_column) - object_y) / radius,
        ]

    collision = local("real_collision_cue_center_x", "real_collision_cue_center_y")
    contact = local("real_collision_contact_point_x", "real_collision_contact_point_y")
    exit_center = local("imaginary_exit_cue_center_x", "imaginary_exit_cue_center_y")
    tangency = local("exit_tangency_point_x", "exit_tangency_point_y")

    incoming = _unit(
        _number(row, "incoming_cb_velocity_x"),
        _number(row, "incoming_cb_velocity_y"),
        "incoming velocity",
    )
    actual = _unit(
        _number(row, "actual_cb_final_velocity_x"),
        _number(row, "actual_cb_final_velocity_y"),
        "final rolling velocity",
    )
    predicted = _unit(tangency[0], tangency[1], "exit-rule direction")

    incoming_heading = math.atan2(incoming[1], incoming[0])
    actual_heading = math.atan2(actual[1], actual[0])
    predicted_heading = math.atan2(predicted[1], predicted[0])
    direction_error = _wrap_degrees(math.degrees(actual_heading - predicted_heading))
    recorded_error = _number(row, "exit_rule_error_deg")
    if abs(_wrap_degrees(direction_error - recorded_error)) > 2e-4:
        raise ValueError(
            "Recorded directions disagree with exit_rule_error_deg: "
            f"vectors={direction_error:.8f}, CSV={recorded_error:.8f}"
        )

    ray_length = 6.6
    arrow_tail_length = 5.55
    arc_radius = 1.72
    delta_radians = math.radians(recorded_error)
    arc_x: list[float] = []
    arc_y: list[float] = []
    for step in range(41):
        heading = predicted_heading + delta_radians * step / 40.0
        arc_x.append(arc_radius * math.cos(heading))
        arc_y.append(arc_radius * math.sin(heading))
    middle_heading = predicted_heading + delta_radians / 2.0

    return {
        "construction": {
            "collision": collision,
            "contact": contact,
            "exit_center": exit_center,
            "tangency": tangency,
            "incoming_path": [
                [collision[0] - 4.7 * incoming[0], collision[1] - 4.7 * incoming[1]],
                [
                    exit_center[0] + 1.35 * incoming[0],
                    exit_center[1] + 1.35 * incoming[1],
                ],
            ],
            "incoming_arrow": [
                [collision[0] - 3.5 * incoming[0], collision[1] - 3.5 * incoming[1]],
                [collision[0] - 1.7 * incoming[0], collision[1] - 1.7 * incoming[1]],
            ],
        },
        "comparison": {
            "incoming_end": [ray_length * incoming[0], ray_length * incoming[1]],
            "actual_end": [ray_length * actual[0], ray_length * actual[1]],
            "actual_arrow_tail": [
                arrow_tail_length * actual[0],
                arrow_tail_length * actual[1],
            ],
            "predicted_end": [
                ray_length * predicted[0],
                ray_length * predicted[1],
            ],
            "predicted_arrow_tail": [
                arrow_tail_length * predicted[0],
                arrow_tail_length * predicted[1],
            ],
            "arc_x": arc_x,
            "arc_y": arc_y,
            "arc_label": [
                2.22 * math.cos(middle_heading),
                2.22 * math.sin(middle_heading),
            ],
            "roll_start_world": [
                _number(row, "actual_final_roll_start_x"),
                _number(row, "actual_final_roll_start_y"),
            ],
            "incoming_heading_deg": math.degrees(incoming_heading),
        },
    }


def _prepare_payload(frame: pd.DataFrame) -> dict[str, Any]:
    """Validate the table and return strict-JSON exact rows plus display metadata."""

    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(
            f"results.csv is missing required columns: {', '.join(missing)}"
        )

    valid = frame.loc[frame["validation_passed"].map(_truthy)].copy()
    if valid.empty:
        raise ValueError("results.csv contains no rows with validation_passed=true")

    valid = valid.sort_values(
        ["ball_ball_model_name", "V0", "cut_angle_deg"], kind="stable"
    )
    records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, float, int]] = set()
    for raw_record in valid.to_dict(orient="records"):
        record = {key: _json_value(value) for key, value in raw_record.items()}
        model = str(record["ball_ball_model_name"])
        speed = _number(record, "V0")
        cut_value = _number(record, "cut_angle_deg")
        cut = int(round(cut_value))
        if abs(cut_value - cut) > 1e-9 or not 1 <= cut <= 89:
            raise ValueError(
                f"Validated cut angle must be an integer in [1, 89]: {cut_value}"
            )
        key = (model, speed, cut)
        if key in seen_keys:
            raise ValueError(f"Duplicate validated trial for model/speed/cut {key!r}")
        seen_keys.add(key)
        record["_viz"] = _display_geometry(record)
        records.append(record)

    models = list(dict.fromkeys(str(row["ball_ball_model_name"]) for row in records))
    models.sort(key=lambda name: (name != "frictionless_elastic", name))
    speeds = sorted({float(row["V0"]) for row in records})
    errors = [float(row["exit_rule_error_deg"]) for row in records]
    angles = [
        value
        for row in records
        for value in (
            float(row["actual_cb_natural_angle_deg"]),
            float(row["exit_rule_angle_deg"]),
        )
    ]

    error_low = min(min(errors), -10.0)
    error_high = max(max(errors), 10.0)
    error_pad = max(2.0, 0.06 * (error_high - error_low))
    angle_low = min(angles)
    angle_high = max(angles)
    angle_pad = max(2.0, 0.06 * (angle_high - angle_low))

    labels = {
        model: MODEL_LABELS.get(model, model.replace("_", " ").title())
        for model in models
    }
    default_model = models[0]
    model_speeds = sorted(
        {
            float(row["V0"])
            for row in records
            if row["ball_ball_model_name"] == default_model
        }
    )
    default_speed = 2.0 if 2.0 in model_speeds else model_speeds[0]
    default_cut = 30

    return {
        "rows": records,
        "models": models,
        "model_labels": labels,
        "speeds": speeds,
        "defaults": {
            "model": default_model,
            "speed": default_speed,
            "cut": default_cut,
        },
        "ranges": {
            "error_y": [error_low - error_pad, error_high + error_pad],
            "angle_y": [angle_low - angle_pad, angle_high + angle_pad],
        },
        "source": {
            "validated_rows": len(records),
            "csv_rows": len(frame),
            "invalid_rows": len(frame) - len(records),
        },
    }


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Exit tangency point rule — pooltool validation</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #07111f;
      --surface: #0e1b2b;
      --surface-2: #12243a;
      --line: #263d58;
      --text: #edf5ff;
      --muted: #9fb3c8;
      --cyan: #42d3e8;
      --violet: #b99aff;
      --amber: #ffbd5b;
      --green: #6ee7a8;
      --red: #ff7f89;
      --plot: #0b342f;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background:
        radial-gradient(circle at 12% 0%, rgba(66, 211, 232, 0.10), transparent 30rem),
        radial-gradient(circle at 95% 10%, rgba(185, 154, 255, 0.10), transparent 34rem),
        var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
        "Segoe UI", sans-serif;
      line-height: 1.45;
    }
    main { width: min(1540px, 100%); margin: 0 auto; padding: 28px 24px 48px; }
    header { display: flex; justify-content: space-between; gap: 24px; align-items: end; }
    h1, h2, h3, p { margin-top: 0; }
    h1 { margin-bottom: 6px; font-size: clamp(1.65rem, 3vw, 2.55rem); letter-spacing: -0.035em; }
    h2 { margin-bottom: 4px; font-size: 1.15rem; }
    h3 { margin: 0; font-size: 0.96rem; }
    .eyebrow { color: var(--cyan); font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; font-size: 0.73rem; }
    .subtitle, .muted { color: var(--muted); }
    .subtitle { margin-bottom: 0; max-width: 72ch; }
    .source-pill, .badge {
      display: inline-flex; align-items: center; gap: 8px; border-radius: 999px;
      padding: 7px 11px; border: 1px solid var(--line); white-space: nowrap;
      background: rgba(14, 27, 43, 0.76); color: var(--muted); font-size: 0.79rem;
    }
    .source-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 0 4px rgba(110, 231, 168, 0.12); }
    .card {
      background: linear-gradient(145deg, rgba(18, 36, 58, 0.94), rgba(10, 23, 38, 0.96));
      border: 1px solid var(--line); border-radius: 16px;
      box-shadow: 0 16px 42px rgba(0, 0, 0, 0.20);
    }
    .controls { margin-top: 24px; padding: 18px; display: grid; grid-template-columns: minmax(260px, 2.2fr) minmax(150px, 0.8fr) minmax(260px, 1.4fr) auto; gap: 16px; align-items: end; }
    label, .control-label { display: block; color: var(--muted); font-size: 0.78rem; font-weight: 650; margin-bottom: 7px; }
    .control-value { color: var(--text); font-variant-numeric: tabular-nums; }
    input[type="range"] { width: 100%; accent-color: var(--cyan); }
    select {
      width: 100%; border: 1px solid var(--line); border-radius: 9px; background: var(--bg);
      color: var(--text); padding: 10px 34px 10px 11px; font: inherit;
    }
    select:focus-visible, input:focus-visible { outline: 3px solid rgba(66, 211, 232, 0.33); outline-offset: 2px; }
    .toggles { display: flex; gap: 14px; align-items: center; min-height: 42px; flex-wrap: wrap; }
    .toggle { display: inline-flex; gap: 8px; align-items: center; margin: 0; color: var(--text); font-size: 0.82rem; white-space: nowrap; }
    .toggle input { accent-color: var(--cyan); width: 16px; height: 16px; }
    .metrics { display: grid; grid-template-columns: repeat(5, minmax(145px, 1fr)); gap: 10px; margin-top: 12px; }
    .metric { padding: 13px 15px; min-height: 82px; }
    .metric-label { color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.07em; }
    .metric-value { margin-top: 4px; font-size: 1.33rem; font-weight: 720; font-variant-numeric: tabular-nums; }
    .metric.actual .metric-value { color: var(--cyan); }
    .metric.predicted .metric-value { color: var(--violet); }
    .metric.error .metric-value { color: var(--amber); }
    .category .metric-value { font-size: 1.12rem; }
    .category-excellent { color: var(--green); }
    .category-usable { color: #d7e879; }
    .category-rough { color: var(--amber); }
    .category-poor, .category-invalid { color: var(--red); }
    .trial-status { margin: 12px 2px 0; color: var(--muted); font-size: 0.84rem; min-height: 1.4em; }
    .panel { margin-top: 24px; padding: 18px; }
    .panel-heading { display: flex; justify-content: space-between; gap: 20px; align-items: start; margin-bottom: 10px; }
    .panel-heading p { margin-bottom: 0; color: var(--muted); font-size: 0.84rem; max-width: 80ch; }
    .geometry-grid { display: grid; grid-template-columns: 1.12fr 0.88fr; gap: 14px; }
    .plot-shell { min-width: 0; border-top: 1px solid rgba(38, 61, 88, 0.74); padding-top: 12px; }
    .plot-kicker { display: flex; justify-content: space-between; gap: 10px; color: var(--muted); font-size: 0.76rem; margin: 0 5px 4px; }
    .plot { width: 100%; height: 520px; }
    .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    .charts-grid .plot { height: 430px; }
    .interpretation { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 14px; }
    .interpretation div { border-left: 2px solid var(--line); padding-left: 12px; color: var(--muted); font-size: 0.81rem; }
    .interpretation strong { display: block; color: var(--text); margin-bottom: 3px; }
    footer { color: var(--muted); font-size: 0.76rem; margin-top: 22px; text-align: center; }
    @media (max-width: 1080px) {
      .controls { grid-template-columns: 1fr 1fr; }
      .metrics { grid-template-columns: repeat(3, 1fr); }
      .geometry-grid, .charts-grid { grid-template-columns: 1fr; }
      .plot { height: 500px; }
    }
    @media (max-width: 660px) {
      main { padding: 20px 12px 36px; }
      header { display: block; }
      .source-pill { margin-top: 14px; }
      .controls { grid-template-columns: 1fr; }
      .metrics { grid-template-columns: 1fr 1fr; }
      .panel { padding: 13px; }
      .panel-heading { display: block; }
      .plot { height: 430px; }
      .interpretation { grid-template-columns: 1fr; }
    }
    @media (max-width: 420px) { .metrics { grid-template-columns: 1fr; } }
  </style>
  <script>__PLOTLY_JS__</script>
</head>
<body>
<main>
  <header>
    <div>
      <div class="eyebrow">Measured pooltool event data</div>
      <h1>Exit tangency point rule validation</h1>
      <p class="subtitle">Compare the cue ball's measured final natural-roll direction with the far-side exit-tangency prediction. Every slider stop selects an exact simulated integer-angle trial.</p>
    </div>
    <div class="source-pill"><span class="source-dot" aria-hidden="true"></span><span id="source-summary"></span></div>
  </header>

  <section class="controls card" aria-label="Trial controls">
    <div>
      <label for="cut-slider">Cut angle <span class="control-value" id="cut-readout">30°</span></label>
      <input id="cut-slider" type="range" min="1" max="89" step="1" value="30">
    </div>
    <div>
      <label for="speed-select">Initial speed</label>
      <select id="speed-select" aria-label="Initial speed"></select>
    </div>
    <div>
      <label for="model-select">Ball–ball model</label>
      <select id="model-select" aria-label="Ball-ball collision model"></select>
    </div>
    <div>
      <span class="control-label">Diagram detail</span>
      <div class="toggles">
        <label class="toggle"><input id="construction-toggle" type="checkbox" checked> Construction</label>
        <label class="toggle"><input id="labels-toggle" type="checkbox" checked> Labels</label>
      </div>
    </div>
  </section>

  <section class="metrics" aria-label="Selected trial metrics">
    <div class="metric actual card"><div class="metric-label">Actual natural angle</div><div class="metric-value" id="metric-actual">—</div></div>
    <div class="metric predicted card"><div class="metric-label">Rule prediction</div><div class="metric-value" id="metric-predicted">—</div></div>
    <div class="metric error card"><div class="metric-label">Signed Δ · actual − predicted</div><div class="metric-value" id="metric-error">—</div></div>
    <div class="metric card"><div class="metric-label">Absolute Δ</div><div class="metric-value" id="metric-absolute">—</div></div>
    <div class="metric category card"><div class="metric-label">Accuracy category</div><div class="metric-value" id="metric-category">—</div></div>
  </section>
  <p class="trial-status" id="trial-status" aria-live="polite"></p>

  <section class="panel card" aria-labelledby="geometry-heading">
    <div class="panel-heading">
      <div><h2 id="geometry-heading">A · Shot geometry and direction comparison</h2><p>The impact construction is shown in measured ball-radius units for detail. The direction view is translated to the recorded start of final natural roll; both rays share that exact origin.</p></div>
      <span class="badge">Equal x/y scale</span>
    </div>
    <div class="geometry-grid">
      <div class="plot-shell">
        <div class="plot-kicker"><strong>Impact and exit construction</strong><span>coordinates relative to O</span></div>
        <div id="construction-plot" class="plot" role="img" aria-label="Collision circle, real collision, imaginary exit, and exit tangency point"></div>
      </div>
      <div class="plot-shell">
        <div class="plot-kicker"><strong>Actual vs predicted direction</strong><span id="roll-origin-label"></span></div>
        <div id="direction-plot" class="plot" role="img" aria-label="Actual and predicted rays with angular error arc"></div>
      </div>
    </div>
  </section>

  <section class="panel card" aria-labelledby="accuracy-heading">
    <div class="panel-heading">
      <div><h2 id="accuracy-heading">B · Accuracy across the full cut-angle sweep</h2><p>The model selector changes the family of measured curves. Speed traces remain separate; the active speed is emphasized and both plots follow the exact selected trial.</p></div>
      <span class="badge">No browser interpolation</span>
    </div>
    <div class="charts-grid">
      <div class="plot-shell">
        <div class="plot-kicker"><strong>Signed rule error</strong><span>reference bands at ±2°, ±5°, ±10°</span></div>
        <div id="error-plot" class="plot" role="img" aria-label="Signed prediction error by cut angle"></div>
      </div>
      <div class="plot-shell">
        <div class="plot-kicker"><strong>Angle comparison</strong><span>active model and speed</span></div>
        <div id="angle-plot" class="plot" role="img" aria-label="Actual natural angle and exit-rule angle by cut angle"></div>
      </div>
    </div>
    <div class="interpretation">
      <div><strong>Near side = real collision</strong>The incoming center line first meets the 2R circle at the recorded impact cue center.</div>
      <div><strong>Far side = geometric prediction</strong>C_exit is the second intersection; P_exit is on the object-ball surface and O → P_exit is radial.</div>
      <div><strong>Defined does not mean accurate</strong>The construction can remain valid while the measured final rolling direction and its prediction separate sharply.</div>
    </div>
  </section>
  <footer>Excellent |Δ| ≤ 2° · Usable 2° &lt; |Δ| ≤ 5° · Rough 5° &lt; |Δ| ≤ 10° · Poor |Δ| &gt; 10°. These are visualization labels for this experiment, not universal coaching standards.</footer>
</main>

<script>
"use strict";
const PAYLOAD = __PAYLOAD_JSON__;
const ROWS = PAYLOAD.rows;
const MODEL_LABELS = PAYLOAD.model_labels;
const COLORS = {
  text: "#edf5ff", muted: "#9fb3c8", grid: "rgba(159,179,200,0.16)",
  cyan: "#42d3e8", violet: "#b99aff", amber: "#ffbd5b",
  green: "#6ee7a8", red: "#ff7f89", paper: "rgba(0,0,0,0)", plot: "#0b342f"
};
const SPEED_COLORS = ["#42d3e8", "#7dd3fc", "#f6c85f", "#ff8f70", "#b99aff", "#6ee7a8"];
const CONFIG = {responsive: true, displaylogo: false, scrollZoom: false, modeBarButtonsToRemove: ["lasso2d", "select2d"]};
const cutSlider = document.getElementById("cut-slider");
const cutReadout = document.getElementById("cut-readout");
const speedSelect = document.getElementById("speed-select");
const modelSelect = document.getElementById("model-select");
const constructionToggle = document.getElementById("construction-toggle");
const labelsToggle = document.getElementById("labels-toggle");

function trialKey(model, speed, cut) { return `${model}|${Number(speed).toFixed(8)}|${Number(cut)}`; }
const ROW_BY_KEY = new Map(ROWS.map(row => [trialKey(row.ball_ball_model_name, row.V0, row.cut_angle_deg), row]));
function exactRow() { return ROW_BY_KEY.get(trialKey(modelSelect.value, speedSelect.value, cutSlider.value)) || null; }
function rowsFor(model, speed) {
  return ROWS.filter(row => row.ball_ball_model_name === model && Number(row.V0) === Number(speed)).sort((a, b) => a.cut_angle_deg - b.cut_angle_deg);
}
function speedsFor(model) { return [...new Set(ROWS.filter(row => row.ball_ball_model_name === model).map(row => Number(row.V0)))].sort((a, b) => a - b); }
function formatSpeed(speed) { return Number(speed).toLocaleString(undefined, {maximumFractionDigits: 6}) + " m/s"; }
function fmt(value, digits = 2) { return Number(value).toFixed(digits) + "°"; }
function fmtSigned(value, digits = 2) { const number = Number(value); return (number > 0 ? "+" : "") + number.toFixed(digits) + "°"; }
function escapeText(value) { return String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;"); }
function baseLayout() {
  return {
    paper_bgcolor: COLORS.paper, plot_bgcolor: "rgba(7,17,31,0.40)",
    font: {family: "Inter, ui-sans-serif, system-ui, sans-serif", color: COLORS.text, size: 12},
    margin: {l: 62, r: 22, t: 24, b: 56}, hoverlabel: {bgcolor: "#12243a", bordercolor: "#3a5574", font: {color: COLORS.text}},
    legend: {orientation: "h", y: 1.08, x: 0, bgcolor: "rgba(0,0,0,0)", font: {size: 11}},
    hovermode: "closest"
  };
}
function axis(title, range) {
  return {title: {text: title, standoff: 8}, range, gridcolor: COLORS.grid, zerolinecolor: "rgba(237,245,255,0.30)", tickfont: {color: COLORS.muted}, fixedrange: false, automargin: true};
}
function circle(cx, cy, radius, lineColor, fillColor, dash = "solid", width = 2) {
  return {type: "circle", xref: "x", yref: "y", x0: cx - radius, x1: cx + radius, y0: cy - radius, y1: cy + radius, line: {color: lineColor, width, dash}, fillcolor: fillColor, layer: "below"};
}
function selectedState() { return {model: modelSelect.value, speed: Number(speedSelect.value), cut: Number(cutSlider.value)}; }

function updateMetrics(row) {
  const ids = ["metric-actual", "metric-predicted", "metric-error", "metric-absolute"];
  if (!row) {
    ids.forEach(id => { document.getElementById(id).textContent = "—"; });
    const category = document.getElementById("metric-category");
    category.textContent = "No valid row"; category.className = "metric-value category-invalid";
    document.getElementById("trial-status").textContent = `No validated exact trial exists at ${cutSlider.value}° for this model/speed. No value is interpolated.`;
    return;
  }
  document.getElementById("metric-actual").textContent = fmtSigned(row.actual_cb_natural_angle_deg);
  document.getElementById("metric-predicted").textContent = fmtSigned(row.exit_rule_angle_deg);
  document.getElementById("metric-error").textContent = fmtSigned(row.exit_rule_error_deg);
  document.getElementById("metric-absolute").textContent = fmt(row.absolute_exit_rule_error_deg);
  const category = document.getElementById("metric-category");
  category.textContent = row.accuracy_category;
  category.className = `metric-value category-${String(row.accuracy_category).toLowerCase()}`;
  const rolling = row.cue_ball_was_rolling_before_collision ? "verified rolling" : "NOT verified";
  const defined = row.exit_rule_defined ? "defined" : "undefined";
  const slip = Number(row.pre_collision_contact_slip_speed).toExponential(2);
  document.getElementById("trial-status").innerHTML = `<strong>${escapeText(MODEL_LABELS[row.ball_ball_model_name])}</strong> · ${formatSpeed(row.V0)} · requested ${fmt(row.cut_angle_deg, 0)} · achieved ${fmt(row.achieved_cut_angle_deg, 4)} · pre-impact ${rolling} (slip ${slip} m/s) · exit construction ${defined}.`;
}

function renderConstruction(row) {
  if (!row) {
    return Plotly.react("construction-plot", [], {...baseLayout(), annotations: [{text: "No validated exact trial", showarrow: false, x: 0.5, y: 0.5, xref: "paper", yref: "paper", font: {color: COLORS.muted, size: 16}}]}, CONFIG);
  }
  const g = row._viz.construction;
  const showConstruction = constructionToggle.checked;
  const showLabels = labelsToggle.checked;
  const data = [
    {x: [g.incoming_path[0][0], g.incoming_path[1][0]], y: [g.incoming_path[0][1], g.incoming_path[1][1]], mode: "lines", name: "Incoming center path", line: {color: "rgba(237,245,255,0.72)", width: 2, dash: "dot"}, hoverinfo: "skip"},
    {x: [0, g.collision[0]], y: [0, g.collision[1]], mode: "lines", name: "Centers at impact", line: {color: "rgba(255,189,91,0.72)", width: 2}, hoverinfo: "skip"},
    {x: [0, g.tangency[0]], y: [0, g.tangency[1]], mode: "lines", name: "O → P_exit (prediction)", line: {color: COLORS.violet, width: 4}, visible: showConstruction, hovertemplate: "Radial theory construction<extra></extra>"},
    {x: [0, g.collision[0], g.exit_center[0], g.contact[0], g.tangency[0]], y: [0, g.collision[1], g.exit_center[1], g.contact[1], g.tangency[1]], mode: "markers", name: "Construction points", visible: showConstruction, marker: {size: [8, 10, 10, 9, 11], color: [COLORS.amber, COLORS.cyan, COLORS.violet, COLORS.amber, COLORS.violet], symbol: ["circle", "circle", "diamond", "x", "star"], line: {color: "#07111f", width: 1}}, text: ["Object center O", "Near intersection / real collision C_hit", "Far intersection C_exit", "Real contact point", "Exit tangency point P_exit"], hovertemplate: "%{text}<br>x/R=%{x:.4f}<br>y/R=%{y:.4f}<extra></extra>"}
  ];
  const shapes = [
    circle(0, 0, 1, "#ffc5d4", "rgba(231,76,110,0.82)"),
    circle(g.collision[0], g.collision[1], 1, "#eaf5ff", "rgba(235,244,250,0.88)"),
  ];
  if (showConstruction) {
    shapes.unshift(circle(0, 0, 2, "rgba(255,189,91,0.88)", "rgba(255,189,91,0.025)", "dash", 2));
    shapes.push(circle(g.exit_center[0], g.exit_center[1], 1, "rgba(185,154,255,0.96)", "rgba(185,154,255,0.10)", "dash", 2));
  }
  const annotations = [{x: g.incoming_arrow[1][0], y: g.incoming_arrow[1][1], ax: g.incoming_arrow[0][0], ay: g.incoming_arrow[0][1], xref: "x", yref: "y", axref: "x", ayref: "y", text: showLabels ? "incoming u" : "", showarrow: true, arrowhead: 3, arrowsize: 1.1, arrowwidth: 2, arrowcolor: "#edf5ff", font: {color: COLORS.text}, xanchor: "left", yshift: 13}];
  if (showLabels) {
    annotations.push(
      {x: 0, y: 0, text: "<b>O</b><br>object ball", showarrow: false, font: {color: "#fff", size: 11}},
      {x: g.collision[0], y: g.collision[1], text: "<b>cue ball</b><br>at real impact", showarrow: false, font: {color: "#07111f", size: 10}},
    );
    if (showConstruction) annotations.push(
      {x: g.collision[0], y: g.collision[1], text: "C_hit · near side", showarrow: true, ax: -58, ay: 46, arrowcolor: COLORS.cyan, bgcolor: "rgba(7,17,31,0.82)", borderpad: 4},
      {x: g.exit_center[0], y: g.exit_center[1], text: "C_exit · far side", showarrow: true, ax: 60, ay: -48, arrowcolor: COLORS.violet, bgcolor: "rgba(7,17,31,0.82)", borderpad: 4},
      {x: g.contact[0], y: g.contact[1], text: "real contact", showarrow: true, ax: -45, ay: -52, arrowcolor: COLORS.amber, bgcolor: "rgba(7,17,31,0.82)", borderpad: 4},
      {x: g.tangency[0], y: g.tangency[1], text: "P_exit · on OB surface", showarrow: true, ax: 66, ay: 38, arrowcolor: COLORS.violet, bgcolor: "rgba(7,17,31,0.82)", borderpad: 4},
      {x: -1.48, y: 1.48, text: "2R collision circle", showarrow: false, textangle: -42, font: {color: COLORS.amber}}
    );
  }
  const layout = {...baseLayout(), margin: {l: 56, r: 24, t: 30, b: 52}, plot_bgcolor: COLORS.plot, xaxis: {...axis("x from O (R)", [-6.25, 6.25]), constrain: "domain"}, yaxis: {...axis("y from O (R)", [-6.25, 6.25]), scaleanchor: "x", scaleratio: 1}, shapes, annotations, uirevision: "construction-camera", showlegend: true};
  return Plotly.react("construction-plot", data, layout, CONFIG);
}

function renderDirection(row) {
  if (!row) {
    document.getElementById("roll-origin-label").textContent = "";
    return Plotly.react("direction-plot", [], {...baseLayout(), annotations: [{text: "No validated exact trial", showarrow: false, x: 0.5, y: 0.5, xref: "paper", yref: "paper", font: {color: COLORS.muted, size: 16}}]}, CONFIG);
  }
  const c = row._viz.comparison;
  const showLabels = labelsToggle.checked;
  document.getElementById("roll-origin-label").textContent = `roll start (${c.roll_start_world[0].toFixed(4)}, ${c.roll_start_world[1].toFixed(4)}) m`;
  const data = [
    {x: [0, c.incoming_end[0]], y: [0, c.incoming_end[1]], mode: "lines", name: "Incoming reference", line: {color: "rgba(237,245,255,0.48)", width: 2, dash: "dot"}, hoverinfo: "skip"},
    {x: [0, c.actual_end[0]], y: [0, c.actual_end[1]], mode: "lines", name: "Actual natural rolling path", line: {color: COLORS.cyan, width: 5}, hovertemplate: `Pooltool final rolling velocity<br>angle ${fmtSigned(row.actual_cb_natural_angle_deg)}<extra></extra>`},
    {x: [0, c.predicted_end[0]], y: [0, c.predicted_end[1]], mode: "lines", name: "Exit tangency rule prediction", line: {color: COLORS.violet, width: 4, dash: "dash"}, hovertemplate: `Translated d_exit<br>angle ${fmtSigned(row.exit_rule_angle_deg)}<extra></extra>`},
    {x: c.arc_x, y: c.arc_y, mode: "lines", name: "Angular error Δ", line: {color: COLORS.amber, width: 4}, hovertemplate: `Δ = actual − predicted<br>${fmtSigned(row.exit_rule_error_deg)}<extra></extra>`},
    {x: [0], y: [0], mode: "markers", name: "Final roll start", marker: {size: 11, color: "#edf5ff", line: {color: "#07111f", width: 2}}, hovertemplate: `Recorded final-roll start<br>x=${c.roll_start_world[0].toFixed(6)} m<br>y=${c.roll_start_world[1].toFixed(6)} m<extra></extra>`}
  ];
  const annotations = [
    {x: c.actual_end[0], y: c.actual_end[1], ax: c.actual_arrow_tail[0], ay: c.actual_arrow_tail[1], xref: "x", yref: "y", axref: "x", ayref: "y", text: showLabels ? `<b>Actual natural roll</b><br>${fmtSigned(row.actual_cb_natural_angle_deg)}` : "", showarrow: true, arrowhead: 3, arrowsize: 1.15, arrowwidth: 4, arrowcolor: COLORS.cyan, font: {color: COLORS.text}, bgcolor: showLabels ? "rgba(7,17,31,0.82)" : "rgba(0,0,0,0)", borderpad: 3},
    {x: c.predicted_end[0], y: c.predicted_end[1], ax: c.predicted_arrow_tail[0], ay: c.predicted_arrow_tail[1], xref: "x", yref: "y", axref: "x", ayref: "y", text: showLabels ? `<b>Exit-rule prediction</b><br>${fmtSigned(row.exit_rule_angle_deg)}` : "", showarrow: true, arrowhead: 3, arrowsize: 1.15, arrowwidth: 3, arrowcolor: COLORS.violet, font: {color: COLORS.text}, bgcolor: showLabels ? "rgba(7,17,31,0.82)" : "rgba(0,0,0,0)", borderpad: 3},
    {x: c.arc_label[0], y: c.arc_label[1], text: `<b>Δ ${fmtSigned(row.exit_rule_error_deg)}</b><br>|Δ| ${fmt(row.absolute_exit_rule_error_deg)}`, showarrow: false, font: {color: COLORS.amber, size: 12}, bgcolor: "rgba(7,17,31,0.88)", bordercolor: "rgba(255,189,91,0.35)", borderpad: 5}
  ];
  const layout = {...baseLayout(), margin: {l: 56, r: 26, t: 30, b: 52}, plot_bgcolor: COLORS.plot, xaxis: {...axis("x from final-roll start (R)", [-7.6, 7.6]), constrain: "domain"}, yaxis: {...axis("y from final-roll start (R)", [-7.6, 7.6]), scaleanchor: "x", scaleratio: 1}, annotations, uirevision: "direction-camera"};
  return Plotly.react("direction-plot", data, layout, CONFIG);
}

function renderErrorPlot(row, state) {
  const modelRows = ROWS.filter(item => item.ball_ball_model_name === state.model);
  const speeds = speedsFor(state.model);
  const traces = speeds.map((speed, index) => {
    const points = rowsFor(state.model, speed);
    const selected = speed === state.speed;
    return {x: points.map(item => item.cut_angle_deg), y: points.map(item => item.exit_rule_error_deg), customdata: points.map(item => [item.absolute_exit_rule_error_deg, item.accuracy_category]), mode: "lines", name: `${formatSpeed(speed)}${selected ? " · selected" : ""}`, line: {color: SPEED_COLORS[index % SPEED_COLORS.length], width: selected ? 3.5 : 1.45}, opacity: selected ? 1 : 0.42, hovertemplate: "Cut %{x:.0f}°<br>Signed Δ %{y:+.3f}°<br>|Δ| %{customdata[0]:.3f}°<br>%{customdata[1]}<extra>%{fullData.name}</extra>"};
  });
  if (row) traces.push({x: [row.cut_angle_deg], y: [row.exit_rule_error_deg], mode: "markers", name: "Selected exact trial", marker: {size: 13, color: COLORS.amber, symbol: "diamond", line: {color: "#07111f", width: 2}}, hovertemplate: `Selected exact trial<br>cut ${fmt(row.cut_angle_deg, 0)}<br>Δ ${fmtSigned(row.exit_rule_error_deg)}<extra></extra>`});
  const shapes = [{type: "line", x0: 1, x1: 89, y0: 0, y1: 0, line: {color: "rgba(237,245,255,0.42)", width: 1}}];
  const thresholdStyles = [{value: 2, color: "rgba(110,231,168,0.48)"}, {value: 5, color: "rgba(255,189,91,0.47)"}, {value: 10, color: "rgba(255,127,137,0.45)"}];
  thresholdStyles.forEach(item => [-1, 1].forEach(sign => shapes.push({type: "line", x0: 1, x1: 89, y0: sign * item.value, y1: sign * item.value, line: {color: item.color, width: 1.2, dash: "dot"}})));
  shapes.push({type: "line", x0: state.cut, x1: state.cut, y0: PAYLOAD.ranges.error_y[0], y1: PAYLOAD.ranges.error_y[1], line: {color: "rgba(255,255,255,0.42)", width: 1, dash: "dash"}});
  const layout = {...baseLayout(), xaxis: axis("Cut angle (degrees)", [1, 89]), yaxis: axis("Actual − predicted (degrees)", PAYLOAD.ranges.error_y), shapes, uirevision: "error-camera", hovermode: "x unified"};
  return Plotly.react("error-plot", traces, layout, CONFIG);
}

function renderAnglePlot(row, state) {
  const points = rowsFor(state.model, state.speed);
  const traces = [
    {x: points.map(item => item.cut_angle_deg), y: points.map(item => item.actual_cb_natural_angle_deg), mode: "lines", name: "Actual natural rolling angle", line: {color: COLORS.cyan, width: 3.4}, hovertemplate: "Cut %{x:.0f}°<br>Actual %{y:+.3f}°<extra></extra>"},
    {x: points.map(item => item.cut_angle_deg), y: points.map(item => item.exit_rule_angle_deg), mode: "lines", name: "Exit tangency rule prediction", line: {color: COLORS.violet, width: 3.2, dash: "dash"}, hovertemplate: "Cut %{x:.0f}°<br>Predicted %{y:+.3f}°<extra></extra>"}
  ];
  if (row) {
    traces.push(
      {x: [row.cut_angle_deg], y: [row.actual_cb_natural_angle_deg], mode: "markers", name: "Selected actual", marker: {size: 12, color: COLORS.cyan, symbol: "circle", line: {color: "#07111f", width: 2}}, hovertemplate: `Selected actual ${fmtSigned(row.actual_cb_natural_angle_deg)}<extra></extra>`},
      {x: [row.cut_angle_deg], y: [row.exit_rule_angle_deg], mode: "markers", name: "Selected prediction", marker: {size: 12, color: COLORS.violet, symbol: "diamond", line: {color: "#07111f", width: 2}}, hovertemplate: `Selected prediction ${fmtSigned(row.exit_rule_angle_deg)}<extra></extra>`}
    );
  }
  const layout = {...baseLayout(), xaxis: axis("Cut angle (degrees)", [1, 89]), yaxis: axis("Signed angle from incoming direction (degrees)", PAYLOAD.ranges.angle_y), shapes: [{type: "line", x0: state.cut, x1: state.cut, y0: PAYLOAD.ranges.angle_y[0], y1: PAYLOAD.ranges.angle_y[1], line: {color: "rgba(255,255,255,0.42)", width: 1, dash: "dash"}}], uirevision: "angle-camera", hovermode: "x unified"};
  return Plotly.react("angle-plot", traces, layout, CONFIG);
}

function populateModels() {
  PAYLOAD.models.forEach(model => { const option = document.createElement("option"); option.value = model; option.textContent = MODEL_LABELS[model]; modelSelect.appendChild(option); });
  modelSelect.value = PAYLOAD.defaults.model;
}
function populateSpeeds(preferred) {
  const available = speedsFor(modelSelect.value); speedSelect.replaceChildren();
  available.forEach(speed => { const option = document.createElement("option"); option.value = String(speed); option.textContent = formatSpeed(speed); speedSelect.appendChild(option); });
  const choice = available.includes(Number(preferred)) ? Number(preferred) : available[0]; speedSelect.value = String(choice);
}

let renderScheduled = false;
function scheduleRender() {
  if (renderScheduled) return;
  renderScheduled = true;
  requestAnimationFrame(() => { renderScheduled = false; renderAll(); });
}
function renderAll() {
  cutReadout.textContent = `${cutSlider.value}°`;
  const state = selectedState();
  const row = exactRow();
  updateMetrics(row);
  renderConstruction(row);
  renderDirection(row);
  renderErrorPlot(row, state);
  renderAnglePlot(row, state);
}

populateModels();
populateSpeeds(PAYLOAD.defaults.speed);
cutSlider.value = String(PAYLOAD.defaults.cut);
document.getElementById("source-summary").textContent = `${PAYLOAD.source.validated_rows} validated exact trials embedded${PAYLOAD.source.invalid_rows ? ` · ${PAYLOAD.source.invalid_rows} flagged rows excluded` : ""}`;
cutSlider.addEventListener("input", scheduleRender);
speedSelect.addEventListener("change", scheduleRender);
modelSelect.addEventListener("change", () => { populateSpeeds(speedSelect.value); scheduleRender(); });
constructionToggle.addEventListener("change", scheduleRender);
labelsToggle.addEventListener("change", scheduleRender);
renderAll();
</script>
</body>
</html>
"""


def generate_interactive_visualization(
    csv_path: str | Path = DEFAULT_CSV_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Generate a self-contained Plotly HTML visualization from validated CSV rows."""

    csv_path = Path(csv_path)
    output_path = Path(output_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Results CSV does not exist: {csv_path}")

    frame = pd.read_csv(csv_path)
    payload = _prepare_payload(frame)
    payload_json = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__PLOTLY_JS__", get_plotlyjs()).replace(
        "__PAYLOAD_JSON__", payload_json
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse standalone regeneration arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help=f"Validated result table (default: {DEFAULT_CSV_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Standalone HTML destination (default: {DEFAULT_OUTPUT_PATH})",
    )
    return parser.parse_args()


def main() -> None:
    """Regenerate the interactive visualization from the CSV without simulating."""

    args = parse_args()
    output = generate_interactive_visualization(args.csv, args.output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
