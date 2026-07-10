# Exit tangency point rule — numerical validation summary

Generated from `results.csv`. Angles are signed counter-clockwise from the
measured incoming cue-ball velocity, so the selected upper-side cuts produce negative
cue-ball deflections. Error is `actual − predicted` and accuracy uses its absolute value.

## 1. What was simulated?

All 712 expected simulations completed and passed validation. The sweep contains cut angles 1°–89° inclusive, initial speeds
1, 2, 3, and 4 m/s, two equal-radius balls on a pocketless 10 m × 10 m table, a
naturally rolling cue ball, and a stationary object ball. No cue strike, side spin,
draw, jump, masse, pocket, or intentional pre-impact sliding was used.

## 2. Pooltool version and API

- `pooltool-billiards`: 0.6.0
- Git revision: `9a8abfe0da4c3b588dd7779e7f8530123170e742`
- Python: 3.13.5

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
1.0e-09 m/s. The stationary object-ball state was checked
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
valid rows is 3.826e-11°. Thus the construction is a
reflection/re-expression of cut angle, not an independent direction law.

## 9. Is the rule physically accurate?

Not as a general natural-angle law. Across all tested rows, 4.9%
are within 2°, 13.3% within 5°, and 28.4% within
10°. The tied best sampled result has |error|=0.2525° at cut 33°
for `frictionless_elastic` across V0 = 1, 2, 3, 4 m/s; the worst has
|error|=88.3035° at cut
89°, 4 m/s,
`frictional_inelastic`. The rule is locally close but diverges strongly for
thin cuts.

## 10. Continuous cut-angle ranges meeting the thresholds

These are piecewise-linear estimates between the exact integer-degree simulations.
They preserve disjoint qualifying bands rather than collapsing isolated regions into
one misleading minimum-to-maximum range.

| Model | V0 (m/s) | |error| ≤ 2° | |error| ≤ 5° | |error| ≤ 10° |
|---|---:|---|---|---|
| Frictionless elastic (ideal) | 1 | [1.00°, 1.34°] ∪ [31.50°, 34.84°] | [1.00°, 3.45°] ∪ [28.74°, 37.18°] | [1.00°, 7.80°] ∪ [23.07°, 40.86°] |
| Frictionless elastic (ideal) | 2 | [1.00°, 1.34°] ∪ [31.50°, 34.84°] | [1.00°, 3.45°] ∪ [28.74°, 37.18°] | [1.00°, 7.80°] ∪ [23.07°, 40.86°] |
| Frictionless elastic (ideal) | 3 | [1.00°, 1.34°] ∪ [31.50°, 34.84°] | [1.00°, 3.45°] ∪ [28.74°, 37.18°] | [1.00°, 7.80°] ∪ [23.07°, 40.86°] |
| Frictionless elastic (ideal) | 4 | [1.00°, 1.34°] ∪ [31.50°, 34.84°] | [1.00°, 3.45°] ∪ [28.74°, 37.18°] | [1.00°, 7.80°] ∪ [23.07°, 40.86°] |
| Frictional inelastic (pooltool default class) | 1 | [1.00°, 1.28°] ∪ [31.64°, 34.92°] | [1.00°, 3.28°] ∪ [28.96°, 37.22°] | [1.00°, 7.34°] ∪ [23.54°, 40.86°] |
| Frictional inelastic (pooltool default class) | 2 | [1.00°, 1.42°] ∪ [30.91°, 34.33°] | [1.00°, 3.66°] ∪ [28.06°, 36.71°] | [1.00°, 8.47°] ∪ [22.00°, 40.44°] |
| Frictional inelastic (pooltool default class) | 3 | [1.00°, 1.47°] ∪ [30.66°, 34.14°] | [1.00°, 3.79°] ∪ [27.75°, 36.54°] | [1.00°, 8.90°] ∪ [21.41°, 40.31°] |
| Frictional inelastic (pooltool default class) | 4 | [1.00°, 1.49°] ∪ [30.58°, 34.07°] | [1.00°, 3.84°] ∪ [27.65°, 36.48°] | [1.00°, 9.05°] ∪ [21.22°, 40.26°] |

## 11. Where it performs best

The smallest sampled error occurs near the nonzero crossing around a 33° cut—close to
a half-ball hit under the stated `1 − sin(cut)` definition—with a separate narrow
small-cut band. The exact tied best sampled result is reported in section 9.

## 12. Where it fails most strongly

The strongest failure is at the thinnest tested cuts, where the exit rule approaches
−90° while the rolling cue ball approaches the incoming line. The exact worst sampled
row is reported in section 9.

## 13. Does initial speed materially change the final angle?

- Frictional inelastic (pooltool default class): maximum cross-speed angular span 1.734812°.
- Frictionless elastic (ideal): maximum cross-speed angular span 0.000000°.

No for the ideal model: its residual numerical span is an extraction check. The
realistic model does show a modest but visible speed effect because its ball-ball
friction coefficient is speed-dependent; the maximum span above can matter near an
accuracy-category boundary.

## 14. Difference between ideal and realistic collision models

The realistic/default-class result differs from the ideal result by a median 0.4446° and a maximum 1.2430° over matched trials.

## 15. Does the rule remain geometrically defined for thin cuts?

`exit_rule_defined` is true for every valid row: **True**. The
near/far roots remain distinct throughout 1°–89°. At exactly 90° they would coalesce,
which is outside this sweep.

## 16. Independent prediction or geometric reformulation?

It is a geometric reformulation of the signed cut angle for this construction. Being
well-defined is not the same as matching the cue ball's natural-roll physics.

## 17. Comparison with known rolling-cue-ball natural-angle behavior

The ideal pooltool result reaches its largest sampled deflection of
33.7486° at cut
28°. It bends back toward the incoming line for both
very full and very thin contacts, reproducing the familiar broad “about 30 degrees”
natural-angle behavior rather than a linearly increasing `−cut angle` rule. The
closed-form ideal natural-angle check agrees with simulation to at most
6.780e-03°.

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

- Expected trials: 712
- Passed: 712
- Explicitly flagged failures: 0
