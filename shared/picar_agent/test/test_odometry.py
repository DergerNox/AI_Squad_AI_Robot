"""Tests for odometry.py: the car's own idea of where it is, from its moves."""

import math

import pytest

from odometry import advance, ahead_probe, novelty, turn_probe

R = 1 / math.radians(200)   # the twin's turning radius at full steering: 200 degrees per metre, 0.29 m


def test_a_straight_drive_moves_along_the_heading():
    assert advance((0.0, 0.0, 0.0), 0.5, 0.0) == pytest.approx((0.5, 0.0, 0.0))
    assert advance((1.0, 1.0, 90.0), 0.5, 0.0) == pytest.approx((1.0, 1.5, 90.0))


def test_reversing_moves_backwards():
    assert advance((0.0, 0.0, 0.0), -0.2, 0.0) == pytest.approx((-0.2, 0.0, 0.0))


def test_a_quarter_circle_to_the_left_ends_one_radius_ahead_and_one_to_the_left():
    assert advance((0.0, 0.0, 0.0), R * math.pi / 2, 90.0) == pytest.approx((R, R, 90.0))


def test_a_quarter_circle_to_the_right_ends_to_the_right():
    assert advance((0.0, 0.0, 0.0), R * math.pi / 2, -90.0) == pytest.approx((R, -R, -90.0))


def test_reversing_with_left_steering_turns_the_front_to_the_right():
    x, y, heading = advance((0.0, 0.0, 0.0), -0.1, -20.0)   # the steering's turn, reversing: negative
    assert x < 0 and heading == pytest.approx(-20.0)


def test_a_turn_probe_looks_past_the_end_of_the_turn():
    assert turn_probe((0.0, 0.0, 0.0), 90, 200, 0.6) == pytest.approx((R, R + 0.6))


def test_ahead_probe_and_novelty():
    assert ahead_probe((0.0, 0.0, 180.0), 1.0) == pytest.approx((-1.0, 0.0))
    assert novelty((0.0, 0.0), [(3.0, 4.0), (0.0, 1.0)]) == pytest.approx(1.0)
    assert novelty((0.0, 0.0), []) == math.inf
