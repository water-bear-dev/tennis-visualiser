"""
src/analysis/video_evaluator.py
Video-level evaluation suite for tennis player tracking, ball trajectory quality,
rally/hit-validation realism, and spot-checked keyframe ground truth metrics.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

from src.utils.roi_utils import is_inside_roi


class VideoEvaluator:
    """
    Computes reference-free invariant metrics across full-video detections/telemetry
    as well as precision/recall/F1 against optional spot-checked keyframe ground truth.
    """

    @staticmethod
    def _box_center(box: tuple | list) -> tuple[float, float]:
        return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

    @staticmethod
    def _box_feet(box: tuple | list) -> tuple[float, float]:
        return ((box[0] + box[2]) / 2.0, float(box[3]))

    @staticmethod
    def _compute_iou(box_a: tuple | list, box_b: tuple | list) -> float:
        xi1 = max(box_a[0], box_b[0])
        yi1 = max(box_a[1], box_b[1])
        xi2 = min(box_a[2], box_b[2])
        yi2 = min(box_a[3], box_b[3])

        inter_w = max(0.0, xi2 - xi1)
        inter_h = max(0.0, yi2 - yi1)
        inter_area = inter_w * inter_h

        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        union_area = area_a + area_b - inter_area

        if union_area <= 0.0:
            return 0.0
        return inter_area / union_area

    @staticmethod
    def _distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def evaluate_player_invariants(
        self,
        frame_detections: list[dict],
        roi_polygon_pixels: Any = None,
        max_jump_px: float = 150.0,
    ) -> dict[str, Any]:
        """
        Evaluates coverage, court-ROI compliance, and spatial continuity for player_1 and player_2.
        """
        total_frames = len(frame_detections)
        results: dict[str, Any] = {'total_frames': total_frames}

        for player_key in ('player_1', 'player_2'):
            detected_frames = 0
            inside_roi_count = 0
            jump_count = 0
            hard_frames: set[int] = set()
            prev_center: tuple[float, float] | None = None

            for idx, frame in enumerate(frame_detections):
                if frame.get('scene_cut', False):
                    prev_center = None

                players = frame.get('players') or {}
                box = players.get(player_key)

                if box is None:
                    hard_frames.add(idx)
                    continue

                detected_frames += 1
                feet = self._box_feet(box)
                if roi_polygon_pixels is None or is_inside_roi(feet, roi_polygon_pixels):
                    inside_roi_count += 1
                else:
                    hard_frames.add(idx)

                center = self._box_center(box)
                if prev_center is not None and self._distance(center, prev_center) > max_jump_px:
                    jump_count += 1
                    hard_frames.add(idx)
                prev_center = center

            coverage_rate = (detected_frames / total_frames) if total_frames > 0 else 0.0
            inside_roi_rate = (inside_roi_count / detected_frames) if detected_frames > 0 else 0.0
            jump_rate = (jump_count / detected_frames) if detected_frames > 0 else 0.0

            results[player_key] = {
                'detected_frames': detected_frames,
                'coverage_rate': round(coverage_rate, 4),
                'inside_roi_rate': round(inside_roi_rate, 4),
                'jump_count': jump_count,
                'jump_rate': round(jump_rate, 4),
                'hard_frames': sorted(hard_frames),
            }

        return results

    def evaluate_ball_invariants(
        self,
        frame_detections: list[dict],
        interpolated_balls: list[tuple[float, float] | None],
        max_step_px: float = 120.0,
    ) -> dict[str, Any]:
        """
        Evaluates raw ball detection coverage, interpolated coverage, large jumps, and V-shaped spikes.
        """
        total_frames = len(frame_detections)
        raw_detected = 0
        interp_detected = 0
        jump_count = 0
        spike_count = 0
        hard_frames: set[int] = set()

        for idx, frame in enumerate(frame_detections):
            raw_ball = frame.get('ball') if frame.get('ball') is not None else frame.get('ball_box')
            if raw_ball is not None:
                raw_detected += 1
            else:
                hard_frames.add(idx)

        n_interp = len(interpolated_balls)
        for idx, pt in enumerate(interpolated_balls):
            if pt is not None:
                interp_detected += 1

            is_cut = idx < total_frames and frame_detections[idx].get('scene_cut', False)
            if idx > 0 and not is_cut and pt is not None and interpolated_balls[idx - 1] is not None:
                step = self._distance(pt, interpolated_balls[idx - 1])
                if step > max_step_px:
                    jump_count += 1
                    hard_frames.add(idx)

            # Detect 3-point V-shaped reversal spike centered at idx - 1
            if idx >= 2 and pt is not None and interpolated_balls[idx - 1] is not None and interpolated_balls[idx - 2] is not None:
                cut_prev = (idx - 1) < total_frames and frame_detections[idx - 1].get('scene_cut', False)
                if not is_cut and not cut_prev:
                    p0 = interpolated_balls[idx - 2]
                    p1 = interpolated_balls[idx - 1]
                    p2 = pt
                    v1 = (p1[0] - p0[0], p1[1] - p0[1])
                    v2 = (p2[0] - p1[0], p2[1] - p1[1])
                    n1 = math.hypot(v1[0], v1[1])
                    n2 = math.hypot(v2[0], v2[1])
                    if n1 > 20.0 and n2 > 20.0:
                        cos_sim = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
                        if cos_sim < -0.5:
                            spike_count += 1
                            hard_frames.add(idx - 1)

        raw_detection_rate = (raw_detected / total_frames) if total_frames > 0 else 0.0
        interpolated_coverage_rate = (interp_detected / n_interp) if n_interp > 0 else 0.0

        return {
            'total_frames': total_frames,
            'raw_detected_frames': raw_detected,
            'raw_detection_rate': round(raw_detection_rate, 4),
            'interpolated_frames': interp_detected,
            'interpolated_coverage_rate': round(interpolated_coverage_rate, 4),
            'jump_count': jump_count,
            'spike_count': spike_count,
            'hard_frames': sorted(hard_frames),
        }

    def evaluate_rally_invariants(
        self,
        telemetry_per_frame: list[dict],
        fps: int = 25,
    ) -> dict[str, Any]:
        """
        Evaluates hit count realism, max rally counter, and rapid-fire false hits.
        """
        hit_frames = [idx for idx, t in enumerate(telemetry_per_frame) if t.get('is_hit', False)]
        max_rally_count = max((int(t.get('rally_count', 0)) for t in telemetry_per_frame), default=0)

        min_hit_gap_frames = 0.4 * fps
        rapid_fire_hits = 0
        for i in range(1, len(hit_frames)):
            if (hit_frames[i] - hit_frames[i - 1]) < min_hit_gap_frames:
                rapid_fire_hits += 1

        return {
            'total_hits': len(hit_frames),
            'max_rally_count': max_rally_count,
            'rapid_fire_hits': rapid_fire_hits,
            'hit_frames': hit_frames,
        }

    @staticmethod
    def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        return {
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
        }

    def evaluate_spot_checked_keyframes(
        self,
        frame_detections: list[dict],
        interpolated_balls: list[tuple[float, float] | None],
        gt_manifest: dict[str, Any],
        iou_threshold: float = 0.5,
        ball_dist_px: float = 25.0,
    ) -> dict[str, Any]:
        """
        Evaluates predictions against a spot-checked keyframe ground truth manifest.

        Expected gt_manifest format:
            {
                "frames": {
                    "120": {"player_1": [x1, y1, x2, y2], "player_2": [x1, y1, x2, y2], "ball": [x, y]},
                    ...
                }
            }
        (Also accepts direct mapping {"120": {...}} if "frames" key is omitted.)
        """
        frames_gt = gt_manifest.get('frames', gt_manifest)
        counts = {
            'player_1': {'tp': 0, 'fp': 0, 'fn': 0},
            'player_2': {'tp': 0, 'fp': 0, 'fn': 0},
            'ball': {'tp': 0, 'fp': 0, 'fn': 0},
        }

        for frame_key, gt in frames_gt.items():
            idx = int(frame_key)
            if idx < 0 or idx >= len(frame_detections):
                continue

            pred_players = frame_detections[idx].get('players') or {}
            for p_key in ('player_1', 'player_2'):
                if p_key not in gt:
                    continue
                gt_box = gt[p_key]
                pred_box = pred_players.get(p_key)

                if gt_box is not None and pred_box is not None:
                    if self._compute_iou(pred_box, gt_box) >= iou_threshold:
                        counts[p_key]['tp'] += 1
                    else:
                        counts[p_key]['fp'] += 1
                        counts[p_key]['fn'] += 1
                elif gt_box is not None and pred_box is None:
                    counts[p_key]['fn'] += 1
                elif gt_box is None and pred_box is not None:
                    counts[p_key]['fp'] += 1

            if 'ball' in gt:
                gt_ball = gt['ball']
                pred_ball = interpolated_balls[idx] if idx < len(interpolated_balls) else frame_detections[idx].get('ball')
                if gt_ball is not None and pred_ball is not None:
                    if self._distance((pred_ball[0], pred_ball[1]), (gt_ball[0], gt_ball[1])) <= ball_dist_px:
                        counts['ball']['tp'] += 1
                    else:
                        counts['ball']['fp'] += 1
                        counts['ball']['fn'] += 1
                elif gt_ball is not None and pred_ball is None:
                    counts['ball']['fn'] += 1
                elif gt_ball is None and pred_ball is not None:
                    counts['ball']['fp'] += 1

        return {k: self._prf(**v) for k, v in counts.items()}

    def evaluate_all(
        self,
        frame_detections: list[dict],
        interpolated_balls: list[tuple[float, float] | None],
        telemetry_per_frame: list[dict],
        roi_polygon_pixels: Any = None,
        fps: int = 25,
        gt_manifest: dict[str, Any] | None = None,
        output_json_path: str | None = None,
    ) -> dict[str, Any]:
        """
        Runs all invariant and optional spot-checked evaluators and optionally writes JSON output.
        """
        report: dict[str, Any] = {
            'players': self.evaluate_player_invariants(frame_detections, roi_polygon_pixels=roi_polygon_pixels),
            'ball': self.evaluate_ball_invariants(frame_detections, interpolated_balls),
            'rally': self.evaluate_rally_invariants(telemetry_per_frame, fps=fps),
        }

        if gt_manifest is not None:
            report['spot_checked'] = self.evaluate_spot_checked_keyframes(
                frame_detections, interpolated_balls, gt_manifest
            )

        if output_json_path:
            out_dir = os.path.dirname(output_json_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2)

        return report

    @staticmethod
    def format_scorecard(report: dict[str, Any]) -> str:
        """Formats an evaluation report dict into a concise console scorecard."""
        lines = ["=== Video Evaluation Scorecard ==="]
        players = report.get('players', {})
        lines.append(f"Frames evaluated: {players.get('total_frames', 0)}")

        for p_key in ('player_1', 'player_2'):
            p = players.get(p_key, {})
            lines.append(
                f"  {p_key}: cov={p.get('coverage_rate', 0):.1%}, "
                f"roi={p.get('inside_roi_rate', 0):.1%}, "
                f"jumps={p.get('jump_count', 0)} ({p.get('jump_rate', 0):.1%}), "
                f"hard_frames={len(p.get('hard_frames', []))}"
            )

        ball = report.get('ball', {})
        lines.append(
            f"  ball: raw_cov={ball.get('raw_detection_rate', 0):.1%}, "
            f"interp_cov={ball.get('interpolated_coverage_rate', 0):.1%}, "
            f"jumps={ball.get('jump_count', 0)}, "
            f"spikes={ball.get('spike_count', 0)}"
        )

        rally = report.get('rally', {})
        lines.append(
            f"  rally: total_hits={rally.get('total_hits', 0)}, "
            f"max_rally={rally.get('max_rally_count', 0)}, "
            f"rapid_fire={rally.get('rapid_fire_hits', 0)}"
        )

        if 'spot_checked' in report:
            lines.append("  Spot-Checked Keyframes:")
            for k, metrics in report['spot_checked'].items():
                lines.append(
                    f"    {k}: P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, "
                    f"F1={metrics['f1']:.3f} (TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']})"
                )

        return "\n".join(lines)
