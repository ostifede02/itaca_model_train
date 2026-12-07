import numpy as np

from itaca_model_train.models.zebra_pose.evaluation.metrics import ObjectScores, add_error, adi_error


def _rot_z(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def test_add_and_adi():
    pts = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    eye, t = np.eye(3), np.array([0, 0, 100.0])
    assert add_error(eye, t + [3, 4, 0], eye, t, pts) == 5.0
    # a 90 degree turn of a symmetric point set: ADD > 0, ADI (closest point) = 0
    assert add_error(_rot_z(90), t, eye, t, pts) > 1.0
    assert adi_error(_rot_z(90), t, eye, t, pts) < 1e-9


def test_scores_summary():
    s = ObjectScores(diameter=100.0, symmetric=False)
    pts = np.zeros((1, 3))
    s.add(np.eye(3), [0, 0, 5], np.eye(3), [0, 0, 0], pts, True)   # 5 mm < 10 mm
    s.add(np.eye(3), [0, 0, 0], np.eye(3), [0, 0, 0], pts, False)  # failed
    out = s.summary()
    assert out["ADD_0.1d"] == 0.5 and out["num_instances"] == 2
