"""Synthetic RGB/QR perception and decentralized target-selection simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass(frozen=True)
class Observation:
    """Local estimate of one candidate ROV made by one observer."""

    target_id: int
    position: np.ndarray
    orientation_error: float
    covariance_trace: float
    visual_quality: float
    range_quality: float
    angle_quality: float
    marker_quality: float
    persistence: float
    motion_cost: float
    mission_benefit: float
    observed_at: int


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters for the synthetic fleet and selector."""

    vehicle_count: int = 6
    steps: int = 240
    dt: float = 0.2
    camera_range: float = 12.0
    marker_min_pixels: float = 18.0
    marker_max_pixels: float = 160.0
    lost_timeout: int = 8
    confirmation_steps: int = 4
    hysteresis_margin: float = 0.10
    seed: int = 7


@dataclass
class SimulationResult:
    """Recorded local decisions and synthetic vehicle motion."""

    positions: np.ndarray
    selected_targets: np.ndarray
    selected_scores: np.ndarray
    switch_events: List[tuple[int, int, Optional[int], int]]


class TargetSelector:
    """Selects one visual target using only an observer's local observations."""

    def __init__(
        self,
        observer_id: int,
        leader_id: int,
        config: SimulationConfig,
    ) -> None:
        self.observer_id = observer_id
        self.leader_id = leader_id
        self.config = config
        self.current_target: Optional[int] = leader_id if observer_id != leader_id else None
        self.last_seen: Dict[int, int] = {}
        self.candidate_streak: Dict[int, int] = {}
        self.switch_count = 0

    def update(
        self,
        observations: Dict[int, Observation],
        step: int,
    ) -> tuple[Optional[int], float, bool]:
        """Update the local target and return (target, score, switched)."""
        for target_id, observation in observations.items():
            self.last_seen[target_id] = observation.observed_at

        scores = {
            target_id: self._score(observation)
            for target_id, observation in observations.items()
        }
        current_score = scores.get(self.current_target, -np.inf)
        current_stale = (
            self.current_target is None
            or step - self.last_seen.get(self.current_target, -10**9)
            > self.config.lost_timeout
        )

        if not scores:
            if (
                self.current_target is not None
                and step - self.last_seen.get(self.current_target, -10**9)
                <= self.config.lost_timeout
            ):
                return self.current_target, 0.0, False
            switched = self.current_target is not None
            self.current_target = None
            return None, 0.0, switched

        best_target = max(scores, key=scores.get)
        best_score = scores[best_target]
        should_switch = current_stale or (
            best_target != self.current_target
            and best_score > current_score + self.config.hysteresis_margin
        )

        if should_switch:
            self.candidate_streak[best_target] = (
                self.candidate_streak.get(best_target, 0) + 1
            )
        else:
            self.candidate_streak.clear()

        confirmed = (
            self.candidate_streak.get(best_target, 0)
            >= self.config.confirmation_steps
        )
        switched = confirmed and best_target != self.current_target
        if switched:
            self.current_target = best_target
            self.switch_count += 1
            self.candidate_streak.clear()

        selected_score = scores.get(self.current_target, best_score)
        return self.current_target, float(selected_score), switched

    def _score(self, observation: Observation) -> float:
        """Evaluate the local edge objective for one candidate."""
        persistence_bonus = 0.12 if observation.target_id == self.current_target else 0.0
        leader_bonus = 0.18 if observation.target_id == self.leader_id else 0.0
        uncertainty_penalty = min(observation.covariance_trace, 1.0)
        return (
            0.38 * observation.visual_quality
            + 0.14 * observation.range_quality
            + 0.12 * observation.angle_quality
            + 0.10 * observation.marker_quality
            + 0.10 * observation.persistence
            + persistence_bonus
            + leader_bonus
            - 0.08 * observation.motion_cost
            - 0.08 * uncertainty_penalty
            + 0.10 * observation.mission_benefit
        )


class SyntheticVision:
    """Generates noisy local RGB/QR-like observations without communication."""

    def __init__(self, config: SimulationConfig, rng: np.random.Generator) -> None:
        self.config = config
        self.rng = rng

    def observe(
        self,
        observer_id: int,
        positions: np.ndarray,
        step: int,
        last_seen: Dict[int, int],
    ) -> Dict[int, Observation]:
        observations: Dict[int, Observation] = {}
        observer_position = positions[observer_id]

        for target_id, target_position in enumerate(positions):
            if target_id == observer_id:
                continue

            relative = target_position - observer_position
            distance = float(np.linalg.norm(relative))
            if distance > self.config.camera_range:
                continue

            direction = relative / max(distance, 1e-6)
            # A slowly varying visibility gap simulates occlusion, glare, and
            # QR decoding failures for one target during the mission.
            forced_gap = (
                target_id == 0
                and observer_id != 0
                and 70 <= step % 160 <= 105
            )
            dropout_probability = min(0.55, 0.03 + 0.025 * distance)
            if forced_gap or self.rng.random() < dropout_probability:
                continue

            frontality = max(0.0, float(direction[0]))
            range_quality = float(np.exp(-((distance - 5.0) ** 2) / 28.0))
            marker_pixels = 1250.0 / max(distance**2, 1.0)
            marker_quality = float(
                np.clip(
                    (marker_pixels - self.config.marker_min_pixels)
                    / (self.config.marker_max_pixels - self.config.marker_min_pixels),
                    0.0,
                    1.0,
                )
            )
            angle_quality = 0.35 + 0.65 * frontality
            quality = float(
                np.clip(
                    0.40 * range_quality
                    + 0.25 * marker_quality
                    + 0.20 * angle_quality
                    + self.rng.normal(0.0, 0.035),
                    0.0,
                    1.0,
                )
            )
            covariance = float(np.clip(0.04 + 0.35 * (1.0 - quality), 0.02, 0.5))
            persistence = float(
                np.clip(
                    1.0 - (step - last_seen.get(target_id, step)) / 12.0,
                    0.0,
                    1.0,
                )
            )
            observations[target_id] = Observation(
                target_id=target_id,
                position=relative + self.rng.normal(0.0, 0.04, size=2),
                orientation_error=float(self.rng.normal(0.0, 0.04)),
                covariance_trace=covariance,
                visual_quality=quality,
                range_quality=range_quality,
                angle_quality=angle_quality,
                marker_quality=marker_quality,
                persistence=persistence,
                motion_cost=float(np.clip(distance / self.config.camera_range, 0.0, 1.0)),
                mission_benefit=1.0 if target_id == 0 else 0.25,
                observed_at=step,
            )

        return observations


def _make_trajectories(config: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
    """Create smooth 2-D ROV trajectories with a temporary leader separation."""
    positions = np.zeros((config.steps, config.vehicle_count, 2), dtype=float)
    phases = rng.uniform(0.0, 2.0 * np.pi, config.vehicle_count)
    radii = np.linspace(2.0, 7.0, config.vehicle_count)

    for step in range(config.steps):
        time = step * config.dt
        leader_offset = np.array([4.5, 0.0]) if 70 <= step % 160 <= 105 else np.zeros(2)
        for vehicle_id in range(config.vehicle_count):
            angle = 0.12 * time + phases[vehicle_id]
            positions[step, vehicle_id] = (
                np.array([radii[vehicle_id] * np.cos(angle), radii[vehicle_id] * np.sin(angle)])
                + 0.45 * np.array([np.cos(0.04 * time), np.sin(0.04 * time)])
            )
            if vehicle_id == 0:
                positions[step, vehicle_id] += leader_offset
    return positions


def run_simulation(config: SimulationConfig) -> SimulationResult:
    """Run the decentralized fleet simulation."""
    if config.vehicle_count < 2:
        raise ValueError("vehicle_count must be at least 2")
    if config.steps < 1:
        raise ValueError("steps must be positive")

    rng = np.random.default_rng(config.seed)
    positions = _make_trajectories(config, rng)
    vision = SyntheticVision(config, rng)
    selectors = [
        TargetSelector(vehicle_id, leader_id=0, config=config)
        for vehicle_id in range(config.vehicle_count)
    ]
    selected_targets = np.full((config.steps, config.vehicle_count), -1, dtype=int)
    selected_scores = np.zeros((config.steps, config.vehicle_count), dtype=float)
    switch_events: List[tuple[int, int, Optional[int], int]] = []

    for step in range(config.steps):
        for vehicle_id, selector in enumerate(selectors):
            observations = vision.observe(
                vehicle_id,
                positions[step],
                step,
                selector.last_seen,
            )
            old_target = selector.current_target
            target, score, switched = selector.update(observations, step)
            selected_targets[step, vehicle_id] = -1 if target is None else target
            selected_scores[step, vehicle_id] = score
            if switched:
                switch_events.append(
                    (step, vehicle_id, old_target, target if target is not None else -1)
                )

    return SimulationResult(
        positions=positions,
        selected_targets=selected_targets,
        selected_scores=selected_scores,
        switch_events=switch_events,
    )
