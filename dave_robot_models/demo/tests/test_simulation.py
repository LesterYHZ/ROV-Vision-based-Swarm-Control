import numpy as np
import pytest

from rov_fleet_demo.simulation import (
    Observation,
    SimulationConfig,
    TargetSelector,
    run_simulation,
)


def _observation(target_id: int, quality: float, step: int = 0) -> Observation:
    return Observation(
        target_id=target_id,
        position=np.zeros(2),
        orientation_error=0.0,
        covariance_trace=0.05,
        visual_quality=quality,
        range_quality=quality,
        angle_quality=quality,
        marker_quality=quality,
        persistence=quality,
        motion_cost=0.1,
        mission_benefit=0.25,
        observed_at=step,
    )


def test_selector_holds_target_until_candidate_is_confirmed() -> None:
    config = SimulationConfig(confirmation_steps=3, hysteresis_margin=0.05)
    selector = TargetSelector(observer_id=1, leader_id=0, config=config)
    selector.update({0: _observation(0, 0.7)}, step=0)

    for step in (1, 2):
        target, _, switched = selector.update(
            {0: _observation(0, 0.5, step), 2: _observation(2, 1.0, step)},
            step=step,
        )
        assert target == 0
        assert not switched

    target, _, switched = selector.update(
        {0: _observation(0, 0.5, 3), 2: _observation(2, 1.0, 3)},
        step=3,
    )
    assert target == 2
    assert switched


def test_simulation_is_deterministic_and_records_edges() -> None:
    config = SimulationConfig(vehicle_count=4, steps=30, seed=3)
    first = run_simulation(config)
    second = run_simulation(config)

    np.testing.assert_array_equal(first.selected_targets, second.selected_targets)
    np.testing.assert_allclose(first.selected_scores, second.selected_scores)
    assert first.positions.shape == (30, 4, 2)
    assert first.selected_targets.shape == (30, 4)
    assert all(
        observer != target
        for row in first.selected_targets
        for observer, target in enumerate(row)
        if target >= 0
    )


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        run_simulation(SimulationConfig(vehicle_count=1))
    with pytest.raises(ValueError):
        run_simulation(SimulationConfig(steps=0))
