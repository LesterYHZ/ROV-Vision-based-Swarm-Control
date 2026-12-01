# Decentralized ROV Visual-Tracking Demo

This repository is a small, runnable reference implementation of a
decentralized visual-tracking strategy for a fleet of underwater remotely
operated vehicles (ROVs). It focuses on the perception and target-selection
layers rather than vehicle dynamics, underwater image processing, or ROS
integration.

The intended system has one RGB camera on each ROV and a uniquely identifiable
QR marker on every vehicle. An ROV detects nearby vehicles, estimates their
relative pose and tracking quality, and independently chooses one vehicle to
track. No ROV receives another ROV's decision. The collection of local choices
is represented as a directed visual-tracking graph: an edge `i -> j` means that
observer ROV `i` currently uses ROV `j` as its visual reference.

The code replaces the physical camera and QR detector with a deterministic,
noise-injected synthetic model. This makes the switching policy easy to
exercise, plot, and test before connecting it to real RGB/QR or QR/PnP
measurements.

## What the simulation demonstrates

The default run contains six ROVs, 240 simulation steps, and a time step of
0.2 seconds. ROV 0 is the preferred leader. Every other ROV initially tries to
track that leader, but the selected target can change when the leader is
temporarily unavailable or when another visible ROV is substantially better.

Each simulation step performs the following sequence:

1. Generate smooth two-dimensional trajectories for all ROVs.
2. For each observer, find candidate vehicles inside the camera range.
3. Simulate QR visibility, decoding dropouts, noisy relative position, and
   quality metrics for each candidate.
4. Score candidates using only that observer's local observations.
5. Apply target persistence, a hysteresis margin, and a confirmation window.
6. Store the selected target, objective score, and any switch event.

The leader is deliberately moved away during a repeating interval
(`70 <= step % 160 <= 105`). During the same interval, observations of the
leader are forced to be unavailable for other vehicles. This creates a
repeatable tracking failure that demonstrates how observers temporarily select
alternate targets and later recover without communication.

The simulation is not a physics or hydrodynamics model. Positions are smooth
2-D paths used to create changing ranges and viewing directions. It does not
model 3-D vehicle attitude, camera distortion, water turbidity, lighting,
currents, controller dynamics, or actual QR image pixels.

## Requirements

- Python 3.10+
- NumPy
- Matplotlib (optional, only for plots)
- Pytest (optional, for the test suite)

NumPy is installed as a runtime dependency. Plotting and test dependencies are
available through the optional extras in `pyproject.toml`.

## Installation and running

From this directory, install the package in editable mode:

```powershell
python -m pip install -e .
```

Run the simulation without plotting:

```powershell
python -m rov_fleet_demo --steps 240 --vehicles 6 --seed 7
```

The console output reports the number of ROVs and steps, followed by every
target switch in the form `observer old_target -> new_target`. The seed makes
the generated trajectories and synthetic observations repeatable.

To enable the optional plot, install the plotting extra and provide an output
path:

```powershell
python -m pip install -e ".[plot]"
python -m rov_fleet_demo --steps 240 --seed 7 --plot outputs\fleet_tracking.png
```

The resulting three-panel figure contains:

1. **Trajectories and final visual graph** - each ROV path and an arrow for
   each selected observer-to-target edge at the final step.
2. **Selected target over time** - the target ID selected by each observer.
   Empty cells indicate that an observer temporarily has no valid target.
3. **Selected-edge objective score** - the local score of the target selected
   by each observer at each step.

The simulation itself does not require Matplotlib; omit `--plot` when plotting
is not needed.

## Command-line options

| Option | Default | Description |
| --- | ---: | --- |
| `--steps` | `240` | Number of simulation steps to run |
| `--vehicles` | `6` | Number of ROVs; must be at least two |
| `--seed` | `7` | NumPy random seed for repeatable results |
| `--plot PATH` | none | Save the three-panel result figure to `PATH` |

The same behavior is available as an installed console script:

```powershell
rov-fleet-demo --vehicles 4 --steps 100
```

## Project layout

```text
rov_fleet_demo/
├── pyproject.toml              # Package metadata and dependencies
├── README.md                   # This overview and usage guide
├── underwater_rov_visual_tracking.md
│                                # Mathematical and system-design background
├── src/
│   └── rov_fleet_demo/
│       ├── __init__.py         # Public Python API exports
│       ├── __main__.py         # Enables: python -m rov_fleet_demo
│       ├── cli.py              # Argument parsing, reporting, and plotting
│       └── simulation.py       # Observations, scoring, and simulation loop
└── tests/
    └── test_simulation.py      # Selector and determinism tests
```

## How the code is organized

### `simulation.py`

- `Observation` is the local record an observer creates for one candidate
  target. It contains relative position, orientation error, covariance trace,
  visibility quality, range/angle/marker quality, persistence, motion cost,
  mission benefit, and the step at which it was observed.
- `SimulationConfig` collects the fleet, camera, timeout, switching, and
  random-seed parameters.
- `SyntheticVision.observe()` is the stand-in for an RGB camera and QR
  pipeline. It filters candidates by range, applies stochastic dropouts and
  the scripted leader visibility gap, and computes noisy quality values.
- `TargetSelector` maintains one observer's local state. It remembers the
  current target and last-seen timestamps, then chooses a candidate from the
  observations supplied to `update()`.
- `_make_trajectories()` creates smooth, repeatable 2-D paths and the
  temporary leader separation.
- `run_simulation()` constructs the trajectories and selectors, runs the
  observer updates, and returns all recorded arrays and switch events in a
  `SimulationResult`.

### `cli.py`

`main()` converts command-line arguments into a `SimulationConfig`, runs the
simulation, prints switch events, and optionally calls `_plot_result()`.
Plotting is imported only when requested, so a normal simulation run remains
usable with the required NumPy dependency alone.

### `tests/test_simulation.py`

The tests verify that:

- a stronger candidate must remain better for the configured confirmation
  window before a switch occurs;
- repeated runs with the same seed produce the same selected targets and
  scores;
- recorded target IDs never point an ROV at itself; and
- invalid fleet sizes and step counts are rejected.

Run the tests with:

```powershell
python -m pip install -e ".[test]"
python -m pytest
```

## Target-selection objective

For observer `i` and candidate target `j`, the simulator creates a local
observation analogous to:

```text
relative pose, covariance, visual quality, range quality,
viewing-angle quality, marker quality, persistence, and motion cost
```

`TargetSelector._score()` combines these values into a practical local
objective:

```text
J(i,j) =
    0.38 * visual_quality
  + 0.14 * range_quality
  + 0.12 * angle_quality
  + 0.10 * marker_quality
  + 0.10 * persistence
  + 0.10 * mission_benefit
  + persistence_bonus
  + leader_bonus
  - 0.08 * motion_cost
  - 0.08 * uncertainty_penalty
```

The leader and mission bonuses express the preference for keeping the fleet
connected to ROV 0. Persistence rewards retaining the current target, while
motion and uncertainty reduce the score of difficult or unreliable tracks.
These weights are intentionally simple and can be changed when evaluating a
different mission policy.

### Switching behavior

The selector does not immediately switch whenever one noisy frame favors a
different ROV:

1. A target is considered stale after it has not been observed for more than
   `lost_timeout` steps.
2. A different candidate must beat the current target by more than
   `hysteresis_margin`.
3. The better candidate must satisfy that condition for
   `confirmation_steps` consecutive updates.
4. If there are no observations, a recently seen target is retained until its
   timeout; after that, the observer reports no target.

This prevents rapid target oscillation caused by noisy quality estimates while
still allowing recovery when the current visual reference is lost.

## Mapping to real RGB/QR perception

`SyntheticVision.observe()` can be replaced by a camera pipeline that:

1. Captures and preprocesses RGB frames.
2. Detects and decodes QR IDs.
3. Uses calibrated camera intrinsics and known QR dimensions with `solvePnP`.
4. Converts marker pose to vehicle-body relative pose using the fixed
   marker-to-body and camera-to-body transforms.
5. Estimates reprojection error or covariance, marker area, viewing angle,
   range, and last-seen time.
6. Constructs `Observation` values and passes them to
   `TargetSelector.update()`.

The selector should continue to receive only the observer's local
observations. In a deployed system, an EKF, factor graph, or another temporal
filter can smooth QR/PnP measurements before they reach the selector. The
background formulation and coordinate-transform details are described in
[`underwater_rov_visual_tracking.md`](underwater_rov_visual_tracking.md).

## Scope and next steps

This demo is intended to validate local decision logic, not to claim that the
full underwater autonomy problem has been solved. Useful next extensions
include:

- replacing synthetic observations with recorded or live camera detections;
- adding 3-D poses, vehicle dynamics, and controller feedback;
- propagating a full covariance matrix instead of its trace;
- testing multiple leaders or mission-dependent target priorities;
- measuring graph connectivity and target-switch latency; and
- integrating the selector with ROS 2 topics and a vehicle state estimator.
