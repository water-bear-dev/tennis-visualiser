"""
scripts/evaluate_video.py
CLI runner to execute the detection/tracking/shot-analysis pipeline on a video
and compute VideoEvaluator invariant and spot-checked metrics.
"""

import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.analysis.shot_detector import ShotDetector
from src.analysis.video_evaluator import VideoEvaluator
from src.court_detector.court_line_detector import CourtLineDetector
from src.detectors.yolo_detector import extract_detections, load_detector
from src.mini_court.mini_court import MiniCourt
from src.trackers.ball_interpolator import interpolate_ball_positions
from src.utils.roi_utils import get_roi_polygon_pixels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate tennis detection, tracking, and rally metrics on a video.")
    parser.add_argument('--video', type=str, default='input.mp4', help='Path to input video file.')
    parser.add_argument('--gt-manifest', type=str, default=None, help='Optional path to spot-checked ground truth JSON.')
    parser.add_argument('--output-json', type=str, default='data/analysis/eval_report.json', help='Path to save evaluation JSON.')
    parser.add_argument('--max-frames', type=int, default=None, help='Optional cap on number of frames to process.')
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)

    gt_manifest = None
    if args.gt_manifest:
        with open(args.gt_manifest, 'r', encoding='utf-8') as f:
            gt_manifest = json.load(f)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: Could not open video '{args.video}'")
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25

    success, sample_frame = cap.read()
    if not success:
        print("Error: Could not read initial frame from video.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    court_detector = CourtLineDetector()
    court_keypoints = court_detector.detect_keypoints(sample_frame, width, height)
    mini_court = MiniCourt(canvas_width=220, canvas_height=420, margin=16)
    mini_court.compute_homography(court_keypoints)
    roi_polygon_pixels = get_roi_polygon_pixels(width, height)

    model = load_detector()
    frame_detections = extract_detections(cap, model, roi_polygon_pixels)
    cap.release()

    if args.max_frames is not None and args.max_frames > 0:
        frame_detections = frame_detections[:args.max_frames]

    interpolated_balls = interpolate_ball_positions(frame_detections)
    shot_detector = ShotDetector(mini_court=mini_court, fps=fps)
    telemetry_per_frame = shot_detector.analyze_rally_and_shots(frame_detections, interpolated_balls)

    evaluator = VideoEvaluator()
    report = evaluator.evaluate_all(
        frame_detections=frame_detections,
        interpolated_balls=interpolated_balls,
        telemetry_per_frame=telemetry_per_frame,
        roi_polygon_pixels=roi_polygon_pixels,
        fps=fps,
        gt_manifest=gt_manifest,
        output_json_path=args.output_json,
    )
    print("\n" + evaluator.format_scorecard(report))
    print(f"\nSaved evaluation report to {args.output_json}")


if __name__ == '__main__':
    main()
