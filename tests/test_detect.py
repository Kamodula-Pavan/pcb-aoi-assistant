import cv2
import numpy as np

from copilot.data import iou
from copilot.detect import Detector, candidates, features, nms
from copilot.metrics import average_precision, evaluate


def board():
    ref = np.full((200, 200), 255, np.uint8)            # white laminate
    cv2.rectangle(ref, (20, 40), (180, 50), 0, -1)      # trace 1 (copper is dark)
    cv2.rectangle(ref, (20, 120), (180, 130), 0, -1)    # trace 2
    return ref


def test_cut_trace_is_a_candidate_and_breaks_connectivity():
    ref = board()
    test = ref.copy()
    test[38:53, 95:105] = 255  # open: copper removed
    boxes = candidates(test, ref)
    assert len(boxes) >= 1
    assert iou(boxes, np.array([[85, 30, 115, 60]])).max() > 0.33
    f = features(test, ref, boxes[0])
    assert f["cc_delta"] >= 1 and f["missing_px"] > 0 and f["added_px"] == 0


def test_bridge_joins_conductors():
    ref = board()
    test = ref.copy()
    test[50:120, 100:106] = 0  # short: copper bridge
    b = candidates(test, ref)[0]
    f = features(test, ref, b)
    assert f["added_px"] > 0 and f["cc_delta"] <= -1


def test_identical_boards_have_no_candidates():
    ref = board()
    assert len(candidates(ref, ref)) == 0


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]])
    assert nms(boxes, np.array([0.9, 0.8, 0.7])) == [0, 2]


def test_ap_perfect_and_metrics():
    assert average_precision([(0.9, True), (0.8, True)], 2) == 1.0
    preds = [(np.array([[0, 0, 10, 10]]), np.array([1]), np.array([0.9]))]
    gts = [(np.array([[0, 0, 10, 10]]), np.array([1]))]
    r = evaluate(preds, gts, 0.33, 0.5)
    assert r["precision"] == 1 and r["recall"] == 1


def test_trained_detector_finds_synthetic_open():
    det = Detector.load("models/detector.joblib")
    ref = cv2.imread("tests/fixtures/ref.png", 0)
    test = cv2.imread("tests/fixtures/test.png", 0)
    found = det.predict(test, ref, min_score=0.5)
    assert any(d.label in ("open", "mousebite") for d in found)
