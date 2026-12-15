import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.analysis.video_evaluator import VideoEvaluator


def test_clean_sequence_invariants():
    print("\n--- Testing VideoEvaluator (Clean Sequence) ---")
    evaluator = VideoEvaluator()
    roi = np.array([[100, 100], [1800, 100], [1800, 1000], [100, 1000]], dtype=np.int32)

    frame_detections = []
    interpolated_balls = []
    telemetry = []

    for f in range(30):
        frame_detections.append({
            'ball': (900.0 + f * 5.0, 500.0),
            'players': {
                'player_1': (880, 700, 960, 920, 0.90),
                'player_2': (890, 200, 950, 340, 0.85),
            },
            'scene_cut': False,
        })
        interpolated_balls.append((900.0 + f * 5.0, 500.0))
        telemetry.append({
            'is_hit': f in (5, 20),
            'rally_count': 1 if f < 20 else 2,
        })

    report = evaluator.evaluate_all(
        frame_detections=frame_detections,
        interpolated_balls=interpolated_balls,
        telemetry_per_frame=telemetry,
        roi_polygon_pixels=roi,
        fps=25,
    )

    assert report['players']['player_1']['coverage_rate'] == 1.0
    assert report['players']['player_2']['coverage_rate'] == 1.0
    assert report['players']['player_1']['inside_roi_rate'] == 1.0
    assert report['players']['player_2']['inside_roi_rate'] == 1.0
    assert report['players']['player_1']['jump_count'] == 0
    assert report['players']['player_2']['jump_count'] == 0
    assert report['ball']['raw_detection_rate'] == 1.0
    assert report['ball']['spike_count'] == 0
    assert report['rally']['total_hits'] == 2
    assert report['rally']['rapid_fire_hits'] == 0
    print("✓ Clean sequence invariants passed.")


def test_failure_sequence_invariants():
    print("\n--- Testing VideoEvaluator (Failure Sequence) ---")
    evaluator = VideoEvaluator()
    roi = np.array([[200, 150], [1700, 150], [1700, 1000], [200, 1000]], dtype=np.int32)

    frame_detections = [
        # Frame 0: Normal
        {'ball': (500.0, 500.0), 'players': {'player_1': (880, 700, 960, 920, 0.90), 'player_2': (890, 200, 950, 340, 0.85)}, 'scene_cut': False},
        # Frame 1: Ball V-spike + P2 outside ROI (umpire lock at x=50) + P2 jump
        {'ball': (580.0, 500.0), 'players': {'player_1': (880, 700, 960, 920, 0.90), 'player_2': (20, 200, 80, 340, 0.47)}, 'scene_cut': False},
        # Frame 2: Ball snaps back (completes V-spike centered at frame 1) + P2 missing
        {'ball': (500.0, 500.0), 'players': {'player_1': (880, 700, 960, 920, 0.90), 'player_2': None}, 'scene_cut': False},
    ]
    interpolated_balls = [(500.0, 500.0), (580.0, 500.0), (500.0, 500.0)]
    # Rapid-fire hits 3 frames apart (< 0.4 * 25 = 10 frames)
    telemetry = [
        {'is_hit': True, 'rally_count': 1},
        {'is_hit': False, 'rally_count': 1},
        {'is_hit': True, 'rally_count': 2},
    ]

    report = evaluator.evaluate_all(
        frame_detections=frame_detections,
        interpolated_balls=interpolated_balls,
        telemetry_per_frame=telemetry,
        roi_polygon_pixels=roi,
        fps=25,
    )

    p2 = report['players']['player_2']
    assert p2['detected_frames'] == 2
    assert p2['inside_roi_rate'] == 0.5, f"Expected 0.5, got {p2['inside_roi_rate']}"
    assert p2['jump_count'] == 1
    assert 1 in p2['hard_frames'] and 2 in p2['hard_frames']
    assert report['ball']['spike_count'] == 1, f"Expected 1 spike, got {report['ball']['spike_count']}"
    assert 1 in report['ball']['hard_frames']
    assert report['rally']['rapid_fire_hits'] == 1
    print("✓ Failure sequence invariants passed.")


def test_spot_checked_keyframes():
    print("\n--- Testing VideoEvaluator (Spot-Checked Keyframes) ---")
    evaluator = VideoEvaluator()

    frame_detections = [
        {'ball': (100.0, 100.0), 'players': {'player_1': (10, 10, 50, 50, 0.9), 'player_2': (200, 200, 250, 250, 0.8)}},
        {'ball': (300.0, 300.0), 'players': {'player_1': (10, 10, 50, 50, 0.9), 'player_2': None}},
    ]
    interpolated_balls = [(100.0, 100.0), (300.0, 300.0)]

    gt_manifest = {
        'frames': {
            '0': {'player_1': [10, 10, 50, 50], 'player_2': [200, 200, 250, 250], 'ball': [102, 102]},
            '1': {'player_1': [10, 10, 50, 50], 'player_2': [200, 200, 250, 250], 'ball': [500, 500]},
        }
    }

    metrics = evaluator.evaluate_spot_checked_keyframes(frame_detections, interpolated_balls, gt_manifest)
    assert metrics['player_1']['precision'] == 1.0 and metrics['player_1']['recall'] == 1.0
    assert metrics['player_2']['tp'] == 1 and metrics['player_2']['fn'] == 1
    assert metrics['player_2']['recall'] == 0.5
    assert metrics['ball']['tp'] == 1 and metrics['ball']['fp'] == 1 and metrics['ball']['fn'] == 1
    print("✓ Spot-checked keyframe metrics passed.")


if __name__ == '__main__':
    test_clean_sequence_invariants()
    test_failure_sequence_invariants()
    test_spot_checked_keyframes()
    print("\nALL VIDEO EVALUATOR TESTS PASSED!")
