"""Numerically validate the exit tangency point rule with pooltool.

The experiment deliberately uses event snapshots rather than rendered trajectories:

* the first BALL_BALL event's initial states define the real collision geometry;
* the cue ball's first later rolling state defines its natural-roll direction; and
* the exit construction is solved from the measured incoming line and pooltool radius.

Run from the repository root with::

    python experiments/exit_tangency_point_rule_validation/\
        exit_tangency_point_rule_validation.py
"""

from __future__ import annotations

import argparse
import logging
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from numpy.typing import NDArray

import pooltool as pt
from pooltool.physics.resolve.resolver import default_resolver

LOGGER = logging.getLogger("exit_tangency_point_rule_validation")

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = EXPERIMENT_DIR.parents[1]
RESULTS_PATH = EXPERIMENT_DIR / "results.csv"
SUMMARY_PATH = EXPERIMENT_DIR / "summary.md"
README_PATH = EXPERIMENT_DIR / "README.md"
ANGLE_PLOT_PATH = EXPERIMENT_DIR / "angle_vs_cut_angle.png"
ERROR_PLOT_PATH = EXPERIMENT_DIR / "error_vs_cut_angle.png"
GEOMETRY_PLOT_PATH = EXPERIMENT_DIR / "geometry_domain.png"
HTML_PATH = EXPERIMENT_DIR / "interactive_visualization.html"

CUE_BALL_ID = "cue"
OBJECT_BALL_ID = "object"
TABLE_SIZE_M = 10.0
OBJECT_CENTER_XY = np.array([5.0, 5.0], dtype=np.float64)
UPSTREAM_DISTANCE_M = 0.5
SIMULATION_TIME_LIMIT_S = 0.8
V0_VALUES = (1.0, 2.0, 3.0, 4.0)
CUT_ANGLES_DEG = tuple(range(1, 90))
MODEL_ENUMS = (
    pt.physics.BallBallModel.FRICTIONLESS_ELASTIC,
    pt.physics.BallBallModel.FRICTIONAL_INELASTIC,
)

ROLLING_SLIP_TOLERANCE_M_S = 1e-9
SPEED_TOLERANCE_M_S = 1e-8
GEOMETRY_TOLERANCE_M = 2e-7
ANGLE_TOLERANCE_DEG = 2e-6
CUT_ANGLE_TOLERANCE_DEG = 2e-6
# CoreBallBallCollision.make_kiss() moves the resolver inputs to 2R + MIN_DIST.
# Over a narrow mid-thin range that shifts its line of centers enough to perturb the
# unspaced closed form by several thousandths of a degree. This optional diagnostic is
# deliberately looser than the actual event-geometry checks, which use pre-event data.
IDEAL_FORMULA_TOLERANCE_DEG = 1e-2

MODEL_LABELS = {
    pt.physics.BallBallModel.FRICTIONLESS_ELASTIC.value: (
        "Frictionless elastic (ideal)"
    ),
    pt.physics.BallBallModel.FRICTIONAL_INELASTIC.value: (
        "Frictional inelastic (pooltool default class)"
    ),
}

CSV_COLUMNS = [
    # Required columns from the experiment request.
    "cut_angle_deg",
    "achieved_cut_angle_deg",
    "ball_hit_fraction",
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
    "near_intersection_parameter",
    "far_intersection_parameter",
    # Reproducibility, event selection, and numerical validation columns.
    "pooltool_version",
    "ball_radius_m",
    "initial_cue_center_x",
    "initial_cue_center_y",
    "pre_collision_speed_m_s",
    "pre_collision_vertical_speed_m_s",
    "pre_collision_side_spin_rad_s",
    "object_ball_was_stationary_before_collision",
    "post_collision_cue_motion_state",
    "actual_final_roll_time_s",
    "actual_final_roll_event_type",
    "actual_final_state_was_rolling",
    "actual_final_contact_slip_speed",
    "no_cushion_collision_before_measurement",
    "line_intersects_collision_circle",
    "near_intersection_exists",
    "far_intersection_exists",
    "near_intersection_matches_collision",
    "far_parameter_is_larger",
    "exit_tangency_point_valid",
    "exit_direction_parallel_to_exit_radius",
    "collision_distance_residual_m",
    "exit_distance_residual_m",
    "tangency_radius_residual_m",
    "tangency_midpoint_residual_m",
    "near_collision_center_residual_m",
    "analytic_exit_rule_angle_deg",
    "analytic_relationship_error_deg",
    "frictionless_natural_angle_formula_deg",
    "frictionless_natural_angle_formula_error_deg",
    "achieved_cut_angle_error_deg",
    "validation_passed",
    "validation_failure",
]

BOOLEAN_COLUMNS = {
    "cue_ball_was_rolling_before_collision",
    "object_ball_was_stationary_before_collision",
    "actual_final_state_was_rolling",
    "no_cushion_collision_before_measurement",
    "line_intersects_collision_circle",
    "near_intersection_exists",
    "far_intersection_exists",
    "near_intersection_matches_collision",
    "far_parameter_is_larger",
    "exit_tangency_point_valid",
    "exit_direction_parallel_to_exit_radius",
    "exit_rule_defined",
    "validation_passed",
}


Vector2 = NDArray[np.float64]


@dataclass(frozen=True)
class ExitGeometry:
    """The exit-rule construction calculated from a collision event snapshot."""

    object_center: Vector2
    collision_cue_center: Vector2
    real_contact_point: Vector2
    exit_cue_center: Vector2
    exit_tangency_point: Vector2
    exit_direction: Vector2
    near_parameter: float
    far_parameter: float
    exit_angle_deg: float
    achieved_cut_angle_deg: float
    checks: dict[str, bool]
    residuals: dict[str, float]


@dataclass(frozen=True)
class NaturalRollMeasurement:
    """A cue-ball velocity sampled when natural rolling resumes."""

    velocity: Vector2
    position: Vector2
    time: float
    event_type: str
    state_is_rolling: bool
    contact_slip_speed: float
    no_cushion_before_measurement: bool


def normalize(vector: Vector2) -> Vector2:
    """Return a unit 2D vector, failing clearly for a zero vector."""

    vector = np.asarray(vector, dtype=np.float64)
    magnitude = float(np.linalg.norm(vector))
    if magnitude <= SPEED_TOLERANCE_M_S:
        raise ValueError(f"Cannot normalize near-zero vector {vector!r}")
    return vector / magnitude


def cross2(vector_a: Vector2, vector_b: Vector2) -> float:
    """Return the scalar z component of a two-dimensional cross product."""

    return float(vector_a[0] * vector_b[1] - vector_a[1] * vector_b[0])


def wrap_angle_deg(angle_deg: float) -> float:
    """Wrap an angle to the half-open interval [-180, 180)."""

    return float((angle_deg + 180.0) % 360.0 - 180.0)


def signed_angle_deg(vector_from: Vector2, vector_to: Vector2) -> float:
    """Return the canonical signed angle from ``vector_from`` to ``vector_to``."""

    unit_from = normalize(vector_from)
    unit_to = normalize(vector_to)
    return math.degrees(
        math.atan2(cross2(unit_from, unit_to), float(np.dot(unit_from, unit_to)))
    )


def accuracy_category(absolute_error_deg: float) -> str:
    """Classify an error using the requested visualization-only thresholds."""

    if absolute_error_deg <= 2.0:
        return "Excellent"
    if absolute_error_deg <= 5.0:
        return "Usable"
    if absolute_error_deg <= 10.0:
        return "Rough"
    return "Poor"


def frictionless_natural_angle_formula(cut_angle_deg: float) -> float:
    """Analytic pooltool ideal-model natural angle for an initially rolling cue."""

    alpha = math.radians(cut_angle_deg)
    numerator = 5.0 * math.sin(alpha) * math.cos(alpha)
    denominator = 2.0 + 5.0 * math.sin(alpha) ** 2
    return -math.degrees(math.atan2(numerator, denominator))


def build_engine(
    model: pt.physics.BallBallModel,
) -> pt.evolution.SimulationEngine:
    """Build a deterministic engine and explicitly select its ball-ball model.

    ``SimulationEngine()`` reads a user resolver file. The source-level
    ``default_resolver()`` is used here so unrelated local configuration cannot alter
    the experiment. This internal API assumption is documented in the generated README.
    """

    resolver = default_resolver()
    resolver.ball_ball = pt.physics.ball_ball_models[model]()
    return pt.evolution.SimulationEngine(
        resolver=resolver  # pyright: ignore[reportCallIssue]
    )


def build_shot(
    *,
    cut_angle_deg: float,
    initial_speed_m_s: float,
    table: pt.Table,
) -> tuple[pt.System, Vector2]:
    """Construct one analytic cut shot with a naturally rolling cue ball."""

    radius = pt.BallParams().R
    alpha = math.radians(cut_angle_deg)
    incoming = np.array([1.0, 0.0], dtype=np.float64)
    line_of_centers = np.array([math.cos(alpha), math.sin(alpha)], dtype=np.float64)
    collision_center = OBJECT_CENTER_XY - 2.0 * radius * line_of_centers
    initial_center = collision_center - UPSTREAM_DISTANCE_M * incoming

    cue_ball = pt.Ball.create(
        CUE_BALL_ID,
        xy=(float(initial_center[0]), float(initial_center[1])),
    )
    object_ball = pt.Ball.create(
        OBJECT_BALL_ID,
        xy=(float(OBJECT_CENTER_XY[0]), float(OBJECT_CENTER_XY[1])),
    )

    velocity = np.array(
        [initial_speed_m_s * incoming[0], initial_speed_m_s * incoming[1], 0.0],
        dtype=np.float64,
    )
    vertical = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    angular_velocity = pt.ptmath.cross(vertical, velocity) / radius

    cue_ball.state.rvw[1] = velocity
    cue_ball.state.rvw[2] = angular_velocity
    cue_ball.state.s = pt.constants.rolling

    cue = pt.Cue(
        cue_ball_id=CUE_BALL_ID  # pyright: ignore[reportCallIssue]
    )
    system = pt.System(
        cue=cue,  # pyright: ignore[reportCallIssue]
        table=table,  # pyright: ignore[reportCallIssue]
        balls=(cue_ball, object_ball),  # pyright: ignore[reportCallIssue]
    )
    return system, initial_center


def find_first_ball_ball_collision(
    events: list[pt.events.Event],
) -> tuple[int, pt.events.Event]:
    """Return the first collision involving exactly the two experiment balls."""

    expected_ids = {CUE_BALL_ID, OBJECT_BALL_ID}
    for index, event in enumerate(events):
        if (
            event.event_type == pt.EventType.BALL_BALL
            and set(event.ids) == expected_ids
        ):
            return index, event
    raise RuntimeError("No cue/object BALL_BALL event was found")


def find_natural_roll_measurement(
    events: list[pt.events.Event],
    collision_index: int,
    collision_event: pt.events.Event,
    radius: float,
) -> NaturalRollMeasurement:
    """Find the first translating rolling cue state after ball-ball collision."""

    post_collision = collision_event.get_ball(CUE_BALL_ID, initial=False)
    post_speed = float(np.linalg.norm(post_collision.state.rvw[1, :2]))
    if (
        post_collision.state.s == pt.constants.rolling
        and post_speed > SPEED_TOLERANCE_M_S
    ):
        slip = float(
            np.linalg.norm(pt.physics.rel_velocity(post_collision.state.rvw, radius))
        )
        return NaturalRollMeasurement(
            velocity=post_collision.state.rvw[1, :2].copy(),
            position=post_collision.state.rvw[0, :2].copy(),
            time=float(collision_event.time),
            event_type=str(collision_event.event_type),
            state_is_rolling=True,
            contact_slip_speed=slip,
            no_cushion_before_measurement=True,
        )

    cushion_types = {
        pt.EventType.BALL_LINEAR_CUSHION,
        pt.EventType.BALL_CIRCULAR_CUSHION,
    }
    for event in events[collision_index + 1 :]:
        if event.event_type in cushion_types:
            raise RuntimeError(
                "A cushion collision occurred before cue-ball natural roll resumed"
            )
        if CUE_BALL_ID not in event.ids:
            continue
        if not event.event_type.has_ball():
            continue

        candidate = event.get_ball(CUE_BALL_ID, initial=False)
        velocity = candidate.state.rvw[1, :2]
        speed = float(np.linalg.norm(velocity))
        if candidate.state.s != pt.constants.rolling or speed <= SPEED_TOLERANCE_M_S:
            continue

        slip = float(
            np.linalg.norm(pt.physics.rel_velocity(candidate.state.rvw, radius))
        )
        return NaturalRollMeasurement(
            velocity=velocity.copy(),
            position=candidate.state.rvw[0, :2].copy(),
            time=float(event.time),
            event_type=str(event.event_type),
            state_is_rolling=True,
            contact_slip_speed=slip,
            no_cushion_before_measurement=True,
        )

    raise RuntimeError(
        "No translating rolling cue-ball state was found after collision"
    )


def calculate_exit_geometry(
    *,
    cue_center: Vector2,
    object_center: Vector2,
    incoming_direction: Vector2,
    radius: float,
) -> ExitGeometry:
    """Solve the incoming center line against the measured ``2R`` circle."""

    incoming = normalize(incoming_direction)
    relative = cue_center - object_center
    longitudinal = float(np.dot(relative, incoming))
    perpendicular = relative - longitudinal * incoming
    half_chord_sq = (2.0 * radius) ** 2 - float(np.dot(perpendicular, perpendicular))

    line_intersects = half_chord_sq >= -(GEOMETRY_TOLERANCE_M**2)
    if not line_intersects:
        raise ValueError(
            "Incoming line misses the 2R collision circle: "
            f"half_chord_sq={half_chord_sq}"
        )
    half_chord = math.sqrt(max(0.0, half_chord_sq))
    roots = sorted((-longitudinal - half_chord, -longitudinal + half_chord))
    near_parameter, far_parameter = (float(roots[0]), float(roots[1]))

    near_center = cue_center + near_parameter * incoming
    exit_center = cue_center + far_parameter * incoming
    real_contact = 0.5 * (object_center + cue_center)
    exit_tangency = 0.5 * (object_center + exit_center)
    exit_direction = normalize(exit_tangency - object_center)

    line_of_centers = normalize(object_center - cue_center)
    achieved_cut_angle = math.degrees(
        math.acos(float(np.clip(np.dot(incoming, line_of_centers), -1.0, 1.0)))
    )
    exit_angle = signed_angle_deg(incoming, exit_direction)
    analytic_angle = -achieved_cut_angle

    collision_distance_residual = abs(
        float(np.linalg.norm(cue_center - object_center)) - 2.0 * radius
    )
    exit_distance_residual = abs(
        float(np.linalg.norm(exit_center - object_center)) - 2.0 * radius
    )
    tangency_radius_residual = abs(
        float(np.linalg.norm(exit_tangency - object_center)) - radius
    )
    midpoint_residual = float(
        np.linalg.norm(exit_tangency - 0.5 * (object_center + exit_center))
    )
    near_residual = float(np.linalg.norm(near_center - cue_center))
    analytic_error = abs(wrap_angle_deg(exit_angle - analytic_angle))
    parallel_error = abs(cross2(exit_direction, normalize(exit_center - object_center)))

    checks = {
        "line_intersects_collision_circle": line_intersects,
        "near_intersection_exists": math.isfinite(near_parameter),
        "far_intersection_exists": math.isfinite(far_parameter),
        "near_intersection_matches_collision": (near_residual <= GEOMETRY_TOLERANCE_M),
        "far_parameter_is_larger": far_parameter > near_parameter,
        "exit_tangency_point_valid": (
            tangency_radius_residual <= GEOMETRY_TOLERANCE_M
            and midpoint_residual <= GEOMETRY_TOLERANCE_M
        ),
        "exit_direction_parallel_to_exit_radius": (
            parallel_error <= ANGLE_TOLERANCE_DEG
        ),
    }
    residuals = {
        "collision_distance_residual_m": collision_distance_residual,
        "exit_distance_residual_m": exit_distance_residual,
        "tangency_radius_residual_m": tangency_radius_residual,
        "tangency_midpoint_residual_m": midpoint_residual,
        "near_collision_center_residual_m": near_residual,
        "analytic_relationship_error_deg": analytic_error,
    }
    return ExitGeometry(
        object_center=object_center.copy(),
        collision_cue_center=cue_center.copy(),
        real_contact_point=real_contact,
        exit_cue_center=exit_center,
        exit_tangency_point=exit_tangency,
        exit_direction=exit_direction,
        near_parameter=near_parameter,
        far_parameter=far_parameter,
        exit_angle_deg=exit_angle,
        achieved_cut_angle_deg=achieved_cut_angle,
        checks=checks,
        residuals=residuals,
    )


def simulate_trial(
    *,
    cut_angle_deg: int,
    initial_speed_m_s: float,
    model: pt.physics.BallBallModel,
    engine: pt.evolution.SimulationEngine,
    table: pt.Table,
) -> dict[str, Any]:
    """Simulate, extract, calculate, and validate one trial."""

    system, initial_center = build_shot(
        cut_angle_deg=cut_angle_deg,
        initial_speed_m_s=initial_speed_m_s,
        table=table,
    )
    pt.simulate(
        system,
        engine=engine,
        inplace=True,
        t_final=SIMULATION_TIME_LIMIT_S,
        max_events=20,
    )

    collision_index, collision = find_first_ball_ball_collision(system.events)
    pre_cue = collision.get_ball(CUE_BALL_ID, initial=True)
    pre_object = collision.get_ball(OBJECT_BALL_ID, initial=True)
    post_cue = collision.get_ball(CUE_BALL_ID, initial=False)
    radius = float(pre_cue.params.R)

    incoming_velocity = pre_cue.state.rvw[1, :2].copy()
    incoming_direction = normalize(incoming_velocity)
    pre_slip = float(np.linalg.norm(pt.physics.rel_velocity(pre_cue.state.rvw, radius)))
    cue_was_rolling = pre_cue.state.s == pt.constants.rolling
    object_was_stationary = (
        pre_object.state.s == pt.constants.stationary
        and float(np.linalg.norm(pre_object.state.rvw[1])) <= SPEED_TOLERANCE_M_S
        and float(np.linalg.norm(pre_object.state.rvw[2])) <= SPEED_TOLERANCE_M_S
    )
    pre_collision_vertical_speed = float(pre_cue.state.rvw[1, 2])
    pre_collision_side_spin = float(pre_cue.state.rvw[2, 2])

    natural = find_natural_roll_measurement(
        system.events, collision_index, collision, radius
    )
    geometry = calculate_exit_geometry(
        cue_center=pre_cue.state.rvw[0, :2],
        object_center=pre_object.state.rvw[0, :2],
        incoming_direction=incoming_direction,
        radius=radius,
    )

    actual_angle = signed_angle_deg(incoming_direction, natural.velocity)
    exit_error = wrap_angle_deg(actual_angle - geometry.exit_angle_deg)
    absolute_error = abs(exit_error)
    cut_error = geometry.achieved_cut_angle_deg - float(cut_angle_deg)
    analytic_exit_angle = -geometry.achieved_cut_angle_deg
    ideal_formula = frictionless_natural_angle_formula(geometry.achieved_cut_angle_deg)
    ideal_formula_error = wrap_angle_deg(actual_angle - ideal_formula)

    validations: dict[str, bool] = {
        "cue state is rolling before collision": cue_was_rolling,
        "pre-collision cloth slip is below tolerance": (
            pre_slip <= ROLLING_SLIP_TOLERANCE_M_S
        ),
        "object ball is stationary before collision": object_was_stationary,
        "cue has no vertical velocity at collision": (
            abs(pre_collision_vertical_speed) <= SPEED_TOLERANCE_M_S
        ),
        "cue has no side spin at collision": (
            abs(pre_collision_side_spin) <= SPEED_TOLERANCE_M_S
        ),
        "requested cut angle is achieved": (abs(cut_error) <= CUT_ANGLE_TOLERANCE_DEG),
        "collision center lies at 2R": (
            geometry.residuals["collision_distance_residual_m"] <= GEOMETRY_TOLERANCE_M
        ),
        "exit center lies at 2R": (
            geometry.residuals["exit_distance_residual_m"] <= GEOMETRY_TOLERANCE_M
        ),
        "exit tangency point lies at R": (
            geometry.residuals["tangency_radius_residual_m"] <= GEOMETRY_TOLERANCE_M
        ),
        "exit tangency point is midpoint": (
            geometry.residuals["tangency_midpoint_residual_m"] <= GEOMETRY_TOLERANCE_M
        ),
        "near root matches collision center": geometry.checks[
            "near_intersection_matches_collision"
        ],
        "far root is the larger root": geometry.checks["far_parameter_is_larger"],
        "exit direction is radial": geometry.checks[
            "exit_direction_parallel_to_exit_radius"
        ],
        "exit rule is analytically -cut angle": (
            geometry.residuals["analytic_relationship_error_deg"] <= ANGLE_TOLERANCE_DEG
        ),
        "actual state is translating natural roll": (
            natural.state_is_rolling
            and float(np.linalg.norm(natural.velocity)) > SPEED_TOLERANCE_M_S
            and natural.contact_slip_speed <= ROLLING_SLIP_TOLERANCE_M_S
        ),
        "no cushion contaminated measurement": (natural.no_cushion_before_measurement),
    }
    validations.update(
        {name.replace("_", " "): passed for name, passed in geometry.checks.items()}
    )
    if model == pt.physics.BallBallModel.FRICTIONLESS_ELASTIC:
        validations["ideal natural-angle formula matches simulation"] = (
            abs(ideal_formula_error) <= IDEAL_FORMULA_TOLERANCE_DEG
        )

    failed_checks = [name for name, passed in validations.items() if not passed]
    validation_passed = not failed_checks
    failure_text = "; ".join(failed_checks)

    row: dict[str, Any] = {
        "cut_angle_deg": cut_angle_deg,
        "achieved_cut_angle_deg": geometry.achieved_cut_angle_deg,
        "ball_hit_fraction": 1.0
        - math.sin(math.radians(geometry.achieved_cut_angle_deg)),
        "V0": initial_speed_m_s,
        "ball_ball_model_name": model.value,
        "cue_ball_was_rolling_before_collision": cue_was_rolling,
        "pre_collision_contact_slip_speed": pre_slip,
        "actual_cb_natural_angle_deg": actual_angle,
        "exit_rule_angle_deg": geometry.exit_angle_deg,
        "exit_rule_defined": all(geometry.checks.values()),
        "exit_rule_error_deg": exit_error,
        "absolute_exit_rule_error_deg": absolute_error,
        "accuracy_category": accuracy_category(absolute_error),
        "incoming_cb_velocity_x": float(incoming_velocity[0]),
        "incoming_cb_velocity_y": float(incoming_velocity[1]),
        "actual_cb_final_velocity_x": float(natural.velocity[0]),
        "actual_cb_final_velocity_y": float(natural.velocity[1]),
        "actual_final_roll_start_x": float(natural.position[0]),
        "actual_final_roll_start_y": float(natural.position[1]),
        "object_ball_center_x": float(geometry.object_center[0]),
        "object_ball_center_y": float(geometry.object_center[1]),
        "real_collision_cue_center_x": float(geometry.collision_cue_center[0]),
        "real_collision_cue_center_y": float(geometry.collision_cue_center[1]),
        "real_collision_contact_point_x": float(geometry.real_contact_point[0]),
        "real_collision_contact_point_y": float(geometry.real_contact_point[1]),
        "imaginary_exit_cue_center_x": float(geometry.exit_cue_center[0]),
        "imaginary_exit_cue_center_y": float(geometry.exit_cue_center[1]),
        "exit_tangency_point_x": float(geometry.exit_tangency_point[0]),
        "exit_tangency_point_y": float(geometry.exit_tangency_point[1]),
        "near_intersection_parameter": geometry.near_parameter,
        "far_intersection_parameter": geometry.far_parameter,
        "pooltool_version": pt.__version__,
        "ball_radius_m": radius,
        "initial_cue_center_x": float(initial_center[0]),
        "initial_cue_center_y": float(initial_center[1]),
        "pre_collision_speed_m_s": float(np.linalg.norm(incoming_velocity)),
        "pre_collision_vertical_speed_m_s": pre_collision_vertical_speed,
        "pre_collision_side_spin_rad_s": pre_collision_side_spin,
        "object_ball_was_stationary_before_collision": object_was_stationary,
        "post_collision_cue_motion_state": int(post_cue.state.s),
        "actual_final_roll_time_s": natural.time,
        "actual_final_roll_event_type": natural.event_type,
        "actual_final_state_was_rolling": natural.state_is_rolling,
        "actual_final_contact_slip_speed": natural.contact_slip_speed,
        "no_cushion_collision_before_measurement": (
            natural.no_cushion_before_measurement
        ),
        **geometry.checks,
        **geometry.residuals,
        "analytic_exit_rule_angle_deg": analytic_exit_angle,
        "frictionless_natural_angle_formula_deg": ideal_formula,
        "frictionless_natural_angle_formula_error_deg": (
            ideal_formula_error
            if model == pt.physics.BallBallModel.FRICTIONLESS_ELASTIC
            else math.nan
        ),
        "achieved_cut_angle_error_deg": cut_error,
        "validation_passed": validation_passed,
        "validation_failure": failure_text,
    }
    return row


def failed_trial_row(
    *,
    cut_angle_deg: int,
    initial_speed_m_s: float,
    model: pt.physics.BallBallModel,
    error: Exception,
) -> dict[str, Any]:
    """Create an explicit CSV row for a structurally failed trial."""

    row: dict[str, Any] = {column: math.nan for column in CSV_COLUMNS}
    row.update(
        {
            "cut_angle_deg": cut_angle_deg,
            "V0": initial_speed_m_s,
            "ball_ball_model_name": model.value,
            "pooltool_version": pt.__version__,
            "accuracy_category": "Invalid",
            "validation_passed": False,
            "validation_failure": f"{type(error).__name__}: {error}",
        }
    )
    for column in BOOLEAN_COLUMNS:
        if column not in {"validation_passed"}:
            row[column] = False
    return row


def run_sweep() -> pd.DataFrame:
    """Run all model/speed/cut combinations without silently dropping failures."""

    table = pt.Table.from_table_specs(
        pt.objects.BilliardTableSpecs(
            l=TABLE_SIZE_M,  # pyright: ignore[reportCallIssue]
            w=TABLE_SIZE_M,  # pyright: ignore[reportCallIssue]
        )
    )
    engines = {model: build_engine(model) for model in MODEL_ENUMS}
    rows: list[dict[str, Any]] = []
    total = len(MODEL_ENUMS) * len(V0_VALUES) * len(CUT_ANGLES_DEG)

    for model in MODEL_ENUMS:
        for speed in V0_VALUES:
            for cut_angle in CUT_ANGLES_DEG:
                trial_number = len(rows) + 1
                if trial_number == 1 or trial_number % 25 == 0:
                    LOGGER.info(
                        "Trial %d/%d: model=%s V0=%.1f cut=%d deg",
                        trial_number,
                        total,
                        model.value,
                        speed,
                        cut_angle,
                    )
                try:
                    row = simulate_trial(
                        cut_angle_deg=cut_angle,
                        initial_speed_m_s=speed,
                        model=model,
                        engine=engines[model],
                        table=table,
                    )
                except Exception as error:  # noqa: BLE001 - failures must become rows
                    LOGGER.exception(
                        "Structural failure for model=%s V0=%.1f cut=%d",
                        model.value,
                        speed,
                        cut_angle,
                    )
                    row = failed_trial_row(
                        cut_angle_deg=cut_angle,
                        initial_speed_m_s=speed,
                        model=model,
                        error=error,
                    )
                if not bool(row["validation_passed"]):
                    LOGGER.error(
                        "Validation failed for model=%s V0=%.1f cut=%d: %s",
                        model.value,
                        speed,
                        cut_angle,
                        row["validation_failure"],
                    )
                rows.append(row)

    frame = pd.DataFrame(rows).reindex(columns=CSV_COLUMNS)
    frame.to_csv(RESULTS_PATH, index=False, float_format="%.15g")
    LOGGER.info("Wrote %d trials to %s", len(frame), RESULTS_PATH)
    return frame


def valid_results(frame: pd.DataFrame) -> pd.DataFrame:
    """Return rows whose complete validation suite passed."""

    return frame.loc[frame["validation_passed"].fillna(False).astype(bool)].copy()


def plot_angles(frame: pd.DataFrame) -> None:
    """Generate the static actual-versus-predicted angle plot."""

    valid = valid_results(frame)
    fig, axis = plt.subplots(figsize=(12, 7), constrained_layout=True)
    colors = {
        pt.physics.BallBallModel.FRICTIONLESS_ELASTIC.value: "#1677ff",
        pt.physics.BallBallModel.FRICTIONAL_INELASTIC.value: "#f97316",
    }
    line_styles = {1.0: ":", 2.0: "--", 3.0: "-.", 4.0: "-"}

    for model_speed, group in valid.groupby(["ball_ball_model_name", "V0"], sort=False):
        assert isinstance(model_speed, tuple)
        model, speed = model_speed
        group = group.sort_values("cut_angle_deg")
        axis.plot(
            group["cut_angle_deg"],
            group["actual_cb_natural_angle_deg"],
            color=colors[str(model)],
            linestyle=line_styles[float(speed)],
            linewidth=1.8,
            label=f"Actual — {MODEL_LABELS[str(model)]}, {speed:g} m/s",
        )

    predicted = valid.groupby("cut_angle_deg", as_index=False)[
        "exit_rule_angle_deg"
    ].mean()
    axis.plot(
        predicted["cut_angle_deg"],
        predicted["exit_rule_angle_deg"],
        color="#a21caf",
        linestyle=(0, (6, 3)),
        linewidth=2.8,
        label="Exit tangency rule prediction",
    )
    axis.axhline(0.0, color="#64748b", linewidth=0.8)
    axis.set(
        title="Pooltool natural-roll angle vs exit tangency rule",
        xlabel="Requested cut angle (degrees)",
        ylabel="Signed angle from incoming direction (degrees)",
        xlim=(1, 89),
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, ncol=2, loc="lower left")
    fig.savefig(ANGLE_PLOT_PATH, dpi=180)
    plt.close(fig)


def plot_errors(frame: pd.DataFrame) -> None:
    """Generate the static signed-error plot with requested thresholds."""

    valid = valid_results(frame)
    fig, axis = plt.subplots(figsize=(12, 7), constrained_layout=True)
    colors = {
        pt.physics.BallBallModel.FRICTIONLESS_ELASTIC.value: "#1677ff",
        pt.physics.BallBallModel.FRICTIONAL_INELASTIC.value: "#f97316",
    }
    line_styles = {1.0: ":", 2.0: "--", 3.0: "-.", 4.0: "-"}
    for model_speed, group in valid.groupby(["ball_ball_model_name", "V0"], sort=False):
        assert isinstance(model_speed, tuple)
        model, speed = model_speed
        group = group.sort_values("cut_angle_deg")
        axis.plot(
            group["cut_angle_deg"],
            group["exit_rule_error_deg"],
            color=colors[str(model)],
            linestyle=line_styles[float(speed)],
            linewidth=1.8,
            label=f"{MODEL_LABELS[str(model)]}, {speed:g} m/s",
        )

    threshold_colors = {2.0: "#16a34a", 5.0: "#ca8a04", 10.0: "#dc2626"}
    for threshold, color in threshold_colors.items():
        for sign in (-1.0, 1.0):
            axis.axhline(
                sign * threshold,
                color=color,
                linestyle=":" if threshold < 10 else "--",
                linewidth=0.9,
                alpha=0.75,
            )
    axis.axhline(0.0, color="#0f172a", linewidth=0.9)
    axis.set(
        title="Exit tangency rule signed error across cut angle",
        xlabel="Requested cut angle (degrees)",
        ylabel="Actual natural angle − predicted angle (degrees)",
        xlim=(1, 89),
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, ncol=2, loc="upper left")
    fig.savefig(ERROR_PLOT_PATH, dpi=180)
    plt.close(fig)


def plot_geometry_domain(frame: pd.DataFrame) -> None:
    """Show whether every construction component exists at every tested cut."""

    conditions = [
        ("Line intersects 2R circle", "line_intersects_collision_circle"),
        ("Near intersection exists", "near_intersection_exists"),
        ("Far intersection exists", "far_intersection_exists"),
        ("Exit tangency point valid", "exit_tangency_point_valid"),
        ("Complete row validation", "validation_passed"),
    ]
    matrix = np.zeros((len(conditions), len(CUT_ANGLES_DEG)), dtype=float)
    for column_index, angle in enumerate(CUT_ANGLES_DEG):
        angle_rows = frame.loc[frame["cut_angle_deg"] == angle]
        for row_index, (_, column) in enumerate(conditions):
            values = angle_rows[column].fillna(False).astype(bool)
            matrix[row_index, column_index] = float(len(values) > 0 and values.all())

    fig, axis = plt.subplots(figsize=(14, 4.8), constrained_layout=True)
    image = axis.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        origin="upper",
        extent=(0.5, 89.5, len(conditions) - 0.5, -0.5),
        cmap=ListedColormap(["#dc2626", "#16a34a"]),
        vmin=0,
        vmax=1,
    )
    axis.set(
        title="Geometric definition and validation domain (all speeds and models)",
        xlabel="Requested cut angle (degrees)",
        yticks=range(len(conditions)),
        yticklabels=[label for label, _ in conditions],
        xticks=[1, 10, 20, 30, 40, 50, 60, 70, 80, 89],
    )
    colorbar = fig.colorbar(image, ax=axis, ticks=[0, 1], shrink=0.75)
    colorbar.ax.set_yticklabels(["Failed", "Passed for every trial"])
    fig.savefig(GEOMETRY_PLOT_PATH, dpi=180)
    plt.close(fig)


def piecewise_linear_intervals(
    x_values: NDArray[np.float64],
    absolute_errors: NDArray[np.float64],
    threshold: float,
) -> list[tuple[float, float]]:
    """Estimate continuous qualifying intervals between one-degree samples."""

    order = np.argsort(x_values)
    x_values = np.asarray(x_values[order], dtype=float)
    absolute_errors = np.asarray(absolute_errors[order], dtype=float)
    pieces: list[tuple[float, float]] = []

    for index in range(len(x_values) - 1):
        x0, x1 = float(x_values[index]), float(x_values[index + 1])
        y0 = float(absolute_errors[index])
        y1 = float(absolute_errors[index + 1])
        below0 = y0 <= threshold
        below1 = y1 <= threshold
        if below0 and below1:
            pieces.append((x0, x1))
        elif below0 != below1:
            if math.isclose(y0, y1):
                crossing = 0.5 * (x0 + x1)
            else:
                crossing = x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)
            pieces.append((x0, crossing) if below0 else (crossing, x1))

    if len(x_values) == 1 and absolute_errors[0] <= threshold:
        pieces.append((float(x_values[0]), float(x_values[0])))

    merged: list[tuple[float, float]] = []
    for start, end in pieces:
        if not merged or start > merged[-1][1] + 1e-9:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def format_intervals(intervals: list[tuple[float, float]]) -> str:
    """Format estimated continuous cut-angle intervals for Markdown."""

    if not intervals:
        return "None"
    return " ∪ ".join(f"[{start:.2f}°, {end:.2f}°]" for start, end in intervals)


def git_revision() -> str:
    """Return the checked-out revision if Git is available."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip()


def write_summary(frame: pd.DataFrame) -> None:
    """Generate the requested evidence-backed summary from measured rows."""

    valid = valid_results(frame)
    failed = frame.loc[~frame["validation_passed"].fillna(False).astype(bool)]
    expected_trials = len(MODEL_ENUMS) * len(V0_VALUES) * len(CUT_ANGLES_DEG)

    interval_lines = [
        "| Model | V0 (m/s) | |error| ≤ 2° | |error| ≤ 5° | |error| ≤ 10° |",
        "|---|---:|---|---|---|",
    ]
    for model_speed, group in valid.groupby(["ball_ball_model_name", "V0"], sort=False):
        assert isinstance(model_speed, tuple)
        model, speed = model_speed
        x_values = group["cut_angle_deg"].to_numpy(dtype=float)
        errors = group["absolute_exit_rule_error_deg"].to_numpy(dtype=float)
        ranges = [
            format_intervals(piecewise_linear_intervals(x_values, errors, threshold))
            for threshold in (2.0, 5.0, 10.0)
        ]
        interval_lines.append(
            f"| {MODEL_LABELS[str(model)]} | {float(speed):g} | "
            f"{ranges[0]} | {ranges[1]} | {ranges[2]} |"
        )

    best_error = float(valid["absolute_exit_rule_error_deg"].min())
    best_rows = valid.loc[
        np.isclose(
            valid["absolute_exit_rule_error_deg"],
            best_error,
            rtol=0.0,
            atol=1e-10,
        )
    ]
    best_cuts = ", ".join(
        f"{angle:g}°" for angle in sorted(best_rows["cut_angle_deg"].unique())
    )
    best_speeds = ", ".join(f"{speed:g}" for speed in sorted(best_rows["V0"].unique()))
    best_models = ", ".join(
        f"`{model}`" for model in sorted(best_rows["ball_ball_model_name"].unique())
    )
    worst = valid.loc[valid["absolute_exit_rule_error_deg"].idxmax()]
    baseline = valid.loc[
        valid["ball_ball_model_name"]
        == pt.physics.BallBallModel.FRICTIONLESS_ELASTIC.value
    ]
    baseline_peak_index = baseline["actual_cb_natural_angle_deg"].abs().idxmax()
    baseline_peak = baseline.loc[baseline_peak_index]

    speed_spans = (
        valid.groupby(["ball_ball_model_name", "cut_angle_deg"])[
            "actual_cb_natural_angle_deg"
        ]
        .agg(lambda values: float(values.max() - values.min()))
        .groupby(level=0)
        .max()
    )
    speed_lines = [
        f"- {MODEL_LABELS[str(model)]}: maximum cross-speed angular span {span:.6f}°."
        for model, span in speed_spans.items()
    ]

    ideal_formula_max_error = (
        baseline["frictionless_natural_angle_formula_error_deg"].abs().max()
    )
    analytic_relationship_max_error = (
        valid["analytic_relationship_error_deg"].abs().max()
    )

    model_difference_text = "Only one model was available."
    model_names = set(valid["ball_ball_model_name"].unique())
    ideal_name = pt.physics.BallBallModel.FRICTIONLESS_ELASTIC.value
    realistic_name = pt.physics.BallBallModel.FRICTIONAL_INELASTIC.value
    if {ideal_name, realistic_name}.issubset(model_names):
        comparison = valid.pivot_table(
            index=["cut_angle_deg", "V0"],
            columns="ball_ball_model_name",
            values="actual_cb_natural_angle_deg",
        ).dropna()
        differences = (comparison[realistic_name] - comparison[ideal_name]).abs()
        model_difference_text = (
            "The realistic/default-class result differs from the ideal result by "
            f"a median {differences.median():.4f}° and a maximum "
            f"{differences.max():.4f}° over matched trials."
        )

    proportions = {
        threshold: 100.0
        * float((valid["absolute_exit_rule_error_deg"] <= threshold).mean())
        for threshold in (2.0, 5.0, 10.0)
    }
    all_geometry_defined = bool(valid["exit_rule_defined"].all())
    completed_text = (
        f"All {expected_trials} expected simulations completed and passed validation."
        if len(valid) == expected_trials and failed.empty
        else (
            f"{len(valid)} of {expected_trials} trials passed; {len(failed)} were "
            "retained as explicitly flagged CSV rows."
        )
    )

    summary = f"""# Exit tangency point rule — numerical validation summary

Generated from `{RESULTS_PATH.name}`. Angles are signed counter-clockwise from the
measured incoming cue-ball velocity, so the selected upper-side cuts produce negative
cue-ball deflections. Error is `actual − predicted` and accuracy uses its absolute value.

## 1. What was simulated?

{completed_text} The sweep contains cut angles 1°–89° inclusive, initial speeds
1, 2, 3, and 4 m/s, two equal-radius balls on a pocketless 10 m × 10 m table, a
naturally rolling cue ball, and a stationary object ball. No cue strike, side spin,
draw, jump, masse, pocket, or intentional pre-impact sliding was used.

## 2. Pooltool version and API

- `pooltool-billiards`: {pt.__version__}
- Git revision: `{git_revision()}`
- Python: {sys.version.split()[0]}

The experiment uses `Ball.create`, `BilliardTableSpecs`, `System`, headless `simulate`,
`Event.get_ball(initial=True/False)`, integer motion-state constants, and
`physics.rel_velocity`. It intentionally uses the source-level
`default_resolver()` before replacing the ball-ball strategy, preventing a user's
`~/.config/pooltool/physics/resolver.yaml` from changing the experiment.

## 3. Ball-ball models tested

- `frictionless_elastic`: ideal equal-mass elastic baseline.
- `frictional_inelastic`: pooltool's default model class, including restitution and
  speed-dependent Alciatore ball-ball friction.

Models are recorded per row and never mixed silently.

## 4. How pure rolling was initialized

For `v = V0 u`, angular velocity was set to
`cross([0, 0, 1], v) / R`; the cue state was set to `constants.rolling`. This makes
the bottom cloth-contact point stationary relative to the cloth and introduces no
vertical-axis side spin.

## 5. How pre-collision rolling was verified

The cue ball's `BALL_BALL` event initial snapshot had to report the rolling state, and
`norm(physics.rel_velocity(rvw, R))` had to be at most
{ROLLING_SLIP_TOLERANCE_M_S:.1e} m/s. The stationary object-ball state was checked
independently. Failed checks remain explicit in `validation_failure`.

## 6. How the actual natural direction was measured

Every tested ball-ball resolver marks the immediate post-impact cue ball as sliding.
The code therefore scans forward from the first cue/object `BALL_BALL` event and uses
the first translating cue state whose final event snapshot is rolling—normally the
cue's `SLIDING_ROLLING` event. It verifies near-zero cloth slip and rejects a cushion
event that occurs first. No direction is inferred from a picture or interpolated path.

## 7. How the exit tangency point was computed

The actual pre-impact cue center, object center, incoming velocity, and ball radius are
read from the collision event. The incoming center line is intersected with the circle
of radius `2R` around the object center. The larger root gives `C_exit`, and
`P_exit = (O + C_exit) / 2`; the prediction is the radial direction `O → P_exit`.

## 8. Analytic relationship to cut angle

Yes. For this fixed side, the numerical prediction satisfies
`exit_rule_angle = −achieved_cut_angle`. The maximum numerical discrepancy over all
valid rows is {analytic_relationship_max_error:.3e}°. Thus the construction is a
reflection/re-expression of cut angle, not an independent direction law.

## 9. Is the rule physically accurate?

Not as a general natural-angle law. Across all tested rows, {proportions[2.0]:.1f}%
are within 2°, {proportions[5.0]:.1f}% within 5°, and {proportions[10.0]:.1f}% within
10°. The tied best sampled result has |error|={best_error:.4f}° at cut {best_cuts}
for {best_models} across V0 = {best_speeds} m/s; the worst has
|error|={worst["absolute_exit_rule_error_deg"]:.4f}° at cut
{worst["cut_angle_deg"]:g}°, {worst["V0"]:g} m/s,
`{worst["ball_ball_model_name"]}`. The rule is locally close but diverges strongly for
thin cuts.

## 10. Continuous cut-angle ranges meeting the thresholds

These are piecewise-linear estimates between the exact integer-degree simulations.
They preserve disjoint qualifying bands rather than collapsing isolated regions into
one misleading minimum-to-maximum range.

{chr(10).join(interval_lines)}

## 11. Where it performs best

The smallest sampled error occurs near the nonzero crossing around a 33° cut—close to
a half-ball hit under the stated `1 − sin(cut)` definition—with a separate narrow
small-cut band. The exact tied best sampled result is reported in section 9.

## 12. Where it fails most strongly

The strongest failure is at the thinnest tested cuts, where the exit rule approaches
−90° while the rolling cue ball approaches the incoming line. The exact worst sampled
row is reported in section 9.

## 13. Does initial speed materially change the final angle?

{chr(10).join(speed_lines)}

No for the ideal model: its residual numerical span is an extraction check. The
realistic model does show a modest but visible speed effect because its ball-ball
friction coefficient is speed-dependent; the maximum span above can matter near an
accuracy-category boundary.

## 14. Difference between ideal and realistic collision models

{model_difference_text}

## 15. Does the rule remain geometrically defined for thin cuts?

`exit_rule_defined` is true for every valid row: **{all_geometry_defined}**. The
near/far roots remain distinct throughout 1°–89°. At exactly 90° they would coalesce,
which is outside this sweep.

## 16. Independent prediction or geometric reformulation?

It is a geometric reformulation of the signed cut angle for this construction. Being
well-defined is not the same as matching the cue ball's natural-roll physics.

## 17. Comparison with known rolling-cue-ball natural-angle behavior

The ideal pooltool result reaches its largest sampled deflection of
{abs(baseline_peak["actual_cb_natural_angle_deg"]):.4f}° at cut
{baseline_peak["cut_angle_deg"]:g}°. It bends back toward the incoming line for both
very full and very thin contacts, reproducing the familiar broad “about 30 degrees”
natural-angle behavior rather than a linearly increasing `−cut angle` rule. The
closed-form ideal natural-angle check agrees with simulation to at most
{ideal_formula_max_error:.3e}°.

## 18. Limitations of pooltool as the physical reference

- Pooltool is a deterministic rigid-ball model, not experimental camera data.
- Cloth friction is isotropic and parameterized; nap, humidity, wear, ball dirt, and
  cloth/ball deformation are omitted.
- The ideal model is deliberately frictionless and elastic at ball-ball contact.
- The realistic comparison is still an instantaneous model with fitted friction and
  restitution, and its parameters are not calibrated to a particular physical table.
- The reported continuous threshold boundaries are interpolated between one-degree
  samples; the exact evidence remains the integer rows in `results.csv`.
- Only one cut side is simulated. Mirroring the side reverses signed angles while
  leaving absolute errors unchanged.

## Validation status

- Expected trials: {expected_trials}
- Passed: {len(valid)}
- Explicitly flagged failures: {len(failed)}
"""
    SUMMARY_PATH.write_text(summary, encoding="utf-8")


def write_readme() -> None:
    """Write reproducibility and interpretation notes for the experiment."""

    readme = f"""# Exit tangency point rule validation

This experiment tests whether the radial line from the object-ball center to the
far-side imaginary exit tangency point predicts a naturally rolling cue ball's final
post-collision rolling direction. Every displayed actual angle comes from pooltool
event data, not from a rendered or hand-estimated trajectory.

## Dependencies

The repository is tested with Python 3.13 and its locked `uv` environment:

```powershell
python -m pip install uv
python -m uv sync --group dev
.\\.venv\\Scripts\\Activate.ps1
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

- `results.csv` — {len(MODEL_ENUMS) * len(V0_VALUES) * len(CUT_ANGLES_DEG)} measured
  trials plus validation flags and geometry.
- `summary.md` — conclusions and continuous threshold-range estimates derived from the
  CSV.
- `angle_vs_cut_angle.png` — measured natural angles versus exit-rule predictions.
- `error_vs_cut_angle.png` — signed prediction error and ±2°/±5°/±10° references.
- `geometry_domain.png` — construction validity across the full tested domain.
- `interactive_visualization.html` — coordinated exact-trial geometry, error, and
  angle-comparison panels.

## Pooltool API assumptions (version {pt.__version__})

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
"""
    README_PATH.write_text(readme, encoding="utf-8")


def generate_outputs(frame: pd.DataFrame) -> None:
    """Generate every non-CSV artifact from the measured result frame."""

    plot_angles(frame)
    plot_errors(frame)
    plot_geometry_domain(frame)
    write_summary(frame)
    write_readme()

    from interactive_visualization import (  # pyright: ignore[reportMissingImports]
        generate_interactive_visualization,
    )

    generate_interactive_visualization(RESULTS_PATH, HTML_PATH)


def parse_args() -> argparse.Namespace:
    """Parse the small reproducibility-oriented command line interface."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help="Regenerate plots, reports, and HTML from an existing results.csv.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the sweep and generate all requested artifacts."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    if args.from_csv:
        if not RESULTS_PATH.exists():
            raise FileNotFoundError(f"Cannot regenerate: {RESULTS_PATH} does not exist")
        frame = pd.read_csv(RESULTS_PATH)
        LOGGER.info("Loaded %d existing rows from %s", len(frame), RESULTS_PATH)
    else:
        frame = run_sweep()

    generate_outputs(frame)
    failures = frame.loc[~frame["validation_passed"].fillna(False).astype(bool)]
    LOGGER.info("Generated all artifacts in %s", EXPERIMENT_DIR)
    if not failures.empty:
        raise SystemExit(
            f"{len(failures)} trials failed validation; inspect validation_failure "
            f"in {RESULTS_PATH}"
        )


if __name__ == "__main__":
    main()
