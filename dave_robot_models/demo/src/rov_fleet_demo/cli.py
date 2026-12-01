"""Command-line entry point for the ROV fleet demo."""

from __future__ import annotations

import argparse
from pathlib import Path

from .simulation import SimulationConfig, run_simulation


def _plot_result(result, output: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    output.parent.mkdir(parents=True, exist_ok=True)
    vehicle_count = result.positions.shape[1]
    time = np.arange(result.positions.shape[0])

    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    trajectory_axis, target_axis, score_axis = axes

    for vehicle_id in range(vehicle_count):
        trajectory_axis.plot(
            result.positions[:, vehicle_id, 0],
            result.positions[:, vehicle_id, 1],
            label=f"ROV {vehicle_id}",
        )
    final_positions = result.positions[-1]
    for observer_id, target_id in enumerate(result.selected_targets[-1]):
        if target_id >= 0:
            trajectory_axis.annotate(
                "",
                xy=final_positions[target_id],
                xytext=final_positions[observer_id],
                arrowprops={"arrowstyle": "->", "alpha": 0.55},
            )
    trajectory_axis.set_title("Trajectories and final visual graph")
    trajectory_axis.set_xlabel("x [m]")
    trajectory_axis.set_ylabel("y [m]")
    trajectory_axis.axis("equal")
    trajectory_axis.legend(fontsize="small")

    target_image = result.selected_targets.T.astype(float)
    target_image[target_image < 0] = float("nan")
    target_axis.imshow(target_image, aspect="auto", interpolation="nearest")
    target_axis.set_title("Selected target over time")
    target_axis.set_xlabel("simulation step")
    target_axis.set_ylabel("observer ROV")
    target_axis.set_yticks(range(vehicle_count))

    score_axis.plot(result.selected_scores)
    score_axis.set_title("Selected-edge objective score")
    score_axis.set_xlabel("simulation step")
    score_axis.set_ylabel("J(i, target)")
    score_axis.grid(alpha=0.25)

    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--vehicles", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()

    config = SimulationConfig(
        steps=args.steps,
        vehicle_count=args.vehicles,
        seed=args.seed,
    )
    result = run_simulation(config)

    print(f"Simulated {args.vehicles} ROVs for {args.steps} steps.")
    print(f"Target switches: {len(result.switch_events)}")
    for step, observer, old_target, new_target in result.switch_events:
        print(
            f"  step={step:03d}: ROV {observer} "
            f"{old_target if old_target is not None else 'none'} -> {new_target}"
        )

    if args.plot:
        try:
            _plot_result(result, args.plot)
        except ImportError as error:
            raise SystemExit(
                "Plotting requires Matplotlib. Install with: "
                "python -m pip install -e \".[plot]\""
            ) from error
        print(f"Saved plot to {args.plot}")
