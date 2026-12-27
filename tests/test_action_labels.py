import numpy as np
import pytest

from driving_model.datasets.action_labels import (
    STRAIGHT,
    SLOW_OR_STOP,
    TURN_LEFT,
    TURN_RIGHT,
    generate_action_labels,
)


def test_straight_motion():
    velocity = np.array([[0.0, 5.0]] * 4)
    labels = generate_action_labels(velocity)
    assert labels.tolist() == [STRAIGHT] * 4


def test_right_turn():
    # Heading changes from forward to the right.
    velocity = np.array([
        [0.0, 5.0],
        [0.0, 5.0],
        [2.0, 5.0],
        [3.0, 4.0],
    ])
    labels = generate_action_labels(velocity)
    assert labels[2] == TURN_RIGHT
    assert labels[3] == TURN_RIGHT


def test_left_turn():
    # Heading changes from forward to the left.
    velocity = np.array([
        [0.0, 5.0],
        [0.0, 5.0],
        [-2.0, 5.0],
        [-3.0, 4.0],
    ])
    labels = generate_action_labels(velocity)
    assert labels[2] == TURN_LEFT
    assert labels[3] == TURN_LEFT


def test_low_speed_is_slow_or_stop():
    velocity = np.array([
        [0.0, 5.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ])
    labels = generate_action_labels(velocity)
    assert labels[1] == SLOW_OR_STOP
    assert labels[2] == SLOW_OR_STOP


def test_deceleration_is_slow_or_stop():
    # 15 FPS / downsample factor 5 = 3 Hz.
    # Speed drops by 2 m/s in one frame: acceleration = -6 m/s^2.
    velocity = np.array([
        [0.0, 10.0],
        [0.0, 8.0],
        [0.0, 8.0],
    ])
    labels = generate_action_labels(velocity)
    assert labels[1] == SLOW_OR_STOP


def test_invalid_velocity_shape():
    with pytest.raises(ValueError):
        generate_action_labels(np.array([1.0, 2.0]))


def test_empty_velocity():
    with pytest.raises(ValueError):
        generate_action_labels(np.empty((0, 2)))
