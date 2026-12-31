"""
Unit tests for V5 accuracy fixes:
  1. Real Broadcast Perspective Homography (`detect_pitch_geometry_from_frame`):
     - Right-pan & left-pan synthetic pitch frames with tilted white lines produce asymmetric H
       matching the real vanishing point & line angles (< 2.5 deg error), NOT symmetric `0.12*w`.
     - Zebra-grass-only frame (zero white lines) activates `homography_source == "grass_stripes"`
       and recovers asymmetric stripe perspective.
     - Uniform green frame falls back gracefully to `homography_source == "fallback_prior"`.
  2. Closed Silence Audit Loophole (`audit_payload_audio_sync_and_silence`):
     - Catches multi-second dead air hidden across an un-narrated middle segment.
  3. Rendered MP4 FFmpeg `silencedetect` Audit (`audit_rendered_mp4_silence`):
     - Flags > 0.65s silent gaps in rendered MP4s, passes clean <= 0.45s gaps, and honors
       optional <= 0.85s intentional climax crowd-roar window.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import tempfile
import unittest
import wave

import cv2
import numpy as np

from vision_pipeline.audio_mastering import audit_rendered_mp4_silence
from vision_pipeline.fullmatch_documentary_builder import audit_payload_audio_sync_and_silence
from vision_pipeline.pitch_homography import (
    build_metric_pitch_grid_zone,
    detect_pitch_geometry_from_frame,
)


def _render_synthetic_pitch_frame(
    vp_x: float,
    vp_y: float,
    draw_white_lines: bool = True,
    draw_zebra_stripes: bool = False,
    top_touchline_slope: float = 0.0,
    w: int = 1280,
    h: int = 720,
) -> np.ndarray:
    """Renders a realistic 3D-projected broadcast pitch frame converging to (vp_x, vp_y)."""
    img = np.full((h, w, 3), (24, 24, 28), dtype=np.uint8)  # dark crowd/stadium band on top
    y_top_mid = int(round(h * 0.18))
    y_bot = int(round(h * 0.94))

    # Fill playable green pitch polygon (respecting optional top touchline slope)
    y_tl = int(round(y_top_mid - top_touchline_slope * (w * 0.5)))
    y_tr = int(round(y_top_mid + top_touchline_slope * (w * 0.5)))
    pitch_poly = np.array([[0, y_tl], [w - 1, y_tr], [w - 1, y_bot], [0, y_bot]], dtype=np.int32)
    cv2.fillPoly(img, [pitch_poly], (42, 138, 46))

    if draw_zebra_stripes:
        # Paint alternating light/dark green mowed bands radiating strictly from (vp_x, vp_y)
        pitch_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(pitch_mask, [pitch_poly], 255)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        # Project each pixel down along vanishing ray to y_bot to get stripe coordinate
        denom = np.where(np.abs(yy - vp_y) > 1.0, yy - vp_y, 1.0)
        x_at_bot = vp_x + (xx - vp_x) * ((y_bot - vp_y) / denom)
        stripe_idx = np.floor(x_at_bot / 115.0).astype(np.int32)
        light = (stripe_idx % 2 == 0) & (pitch_mask > 0)
        dark = (stripe_idx % 2 != 0) & (pitch_mask > 0)
        img[light] = (54, 162, 58)
        img[dark] = (34, 118, 38)

    if draw_white_lines:
        # Far touchline
        cv2.line(img, (0, y_tl), (w - 1, y_tr), (242, 245, 242), 4, cv2.LINE_AA)
        # Near touchline
        cv2.line(img, (0, y_bot - 4), (w - 1, y_bot - 4), (242, 245, 242), 4, cv2.LINE_AA)
        # 4 vertical pitch lines (penalty box / 6-yard / halfway) radiating from (vp_x, vp_y)
        for xb in (w * 0.22, w * 0.48, w * 0.72, w * 0.92):
            alpha = (xb - vp_x) / (y_bot - vp_y)
            xt = xb - alpha * (y_bot - y_top_mid)
            yt = y_top_mid + top_touchline_slope * (xt - w * 0.5)
            cv2.line(
                img,
                (int(round(xt)), int(round(yt))),
                (int(round(xb)), int(round(y_bot))),
                (245, 245, 245),
                5,
                cv2.LINE_AA,
            )
    return img


def _write_mp4_with_audio_segments(
    mp4_path: Path,
    segments_spec: list[tuple[float, bool]],
    sr: int = 48000,
) -> Path:
    """Writes a real H.264 + AAC MP4 whose audio track has exact tone vs silence intervals."""
    wav_p = mp4_path.with_suffix(".wav")
    chunks: list[np.ndarray] = []
    for dur_s, is_tone in segments_spec:
        n = int(round(dur_s * sr))
        if is_tone:
            t = np.linspace(0.0, dur_s, n, endpoint=False)
            sig = 0.28 * np.sin(2.0 * np.pi * 240.0 * t)
        else:
            sig = np.zeros(n, dtype=np.float64)
        chunks.append(sig)
    mono = np.concatenate(chunks)
    total_dur = len(mono) / float(sr)
    stereo = np.stack([mono, mono], axis=1)
    pcm = (np.clip(stereo, -0.99, 0.99) * 32767.0).astype(np.int16)
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c=0x1e6422:s=320x180:r=15:d={total_dur:.3f}",
            "-i", str(wav_p),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", str(sr), "-ac", "2",
            "-shortest", str(mp4_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wav_p.unlink(missing_ok=True)
    return mp4_path


class TestV5HomographyAndSilenceAudit(unittest.TestCase):
    def test_1_right_pan_and_left_pan_pitch_lines_produce_asymmetric_homography(self) -> None:
        w, h = 1280, 720
        y_bot = h * 0.94

        # (a) Right-pan penalty box shot: vanishing point far to the LEFT (vp_x = -320, vp_y = -900)
        # Vertical lines near right side (x=0.75w) tilt ~38 deg (`\`)!
        rp_vp_x, rp_vp_y = -320.0, -900.0
        frame_right = _render_synthetic_pitch_frame(rp_vp_x, rp_vp_y, draw_white_lines=True, w=w, h=h)
        geom_r = detect_pitch_geometry_from_frame(frame_right)
        self.assertEqual(geom_r["homography_source"], "pitch_lines")
        src_r = geom_r["src_pts"]
        # Top-left corner MUST shift far LEFT of the old hardcoded 0.12*w (153.6px) — in fact < 0!
        self.assertLess(float(src_r[0, 0]), 40.0, f"Right-pan x_tl should shift left, got {src_r[0, 0]}")
        self.assertLess(float(src_r[1, 0]), w - 0.25 * w, f"Right-pan x_tr should shift left, got {src_r[1, 0]}")

        # Verify projected 1x3 metric grid vertical divider matches the true tilted line angle within < 2.5 deg!
        z_r = build_metric_pitch_grid_zone(
            origin_x_m=62.0,
            origin_y_m=18.0,
            grid_cells=[(0, 0), (1, 0), (2, 0)],
            cell_w_m=6.0,
            cell_h_m=24.0,
            H_img_to_world=geom_r["H"],
            src_w=w,
            src_h=h,
        )
        p1, p2 = z_r["gridLinesPct"][0]
        x1, y1 = (p1[0] / 100.0) * w, (p1[1] / 100.0) * h
        x2, y2 = (p2[0] / 100.0) * w, (p2[1] / 100.0) * h
        if y2 < y1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        proj_alpha = (x2 - x1) / max(1.0, y2 - y1)
        x_mid, y_mid = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        true_alpha = (x_mid - rp_vp_x) / (y_mid - rp_vp_y)
        err_deg = abs(math.degrees(math.atan(proj_alpha)) - math.degrees(math.atan(true_alpha)))
        self.assertLess(err_deg, 2.5, f"Right-pan grid divider tilt error={err_deg:.2f} deg (>= 2.5 deg)")

        # (b) Left-pan shot: vanishing point far to the RIGHT (vp_x = w + 320, vp_y = -900)
        lp_vp_x, lp_vp_y = w + 320.0, -900.0
        frame_left = _render_synthetic_pitch_frame(lp_vp_x, lp_vp_y, draw_white_lines=True, w=w, h=h)
        geom_l = detect_pitch_geometry_from_frame(frame_left)
        self.assertEqual(geom_l["homography_source"], "pitch_lines")
        src_l = geom_l["src_pts"]
        # Mirror asymmetry: top corners shift far RIGHT!
        self.assertGreater(float(src_l[0, 0]), 0.25 * w, f"Left-pan x_tl should shift right, got {src_l[0, 0]}")
        self.assertGreater(float(src_l[1, 0]), w - 40.0, f"Left-pan x_tr should shift right, got {src_l[1, 0]}")

    def test_2_zebra_grass_stripe_fallback_and_uniform_prior_fallback(self) -> None:
        w, h = 1280, 720
        # ZERO white pitch lines — ONLY tilted mowed zebra grass stripes (right-pan vp_x = -260)
        frame_stripes = _render_synthetic_pitch_frame(
            vp_x=-260.0,
            vp_y=-1000.0,
            draw_white_lines=False,
            draw_zebra_stripes=True,
            w=w,
            h=h,
        )
        geom_s = detect_pitch_geometry_from_frame(frame_stripes)
        self.assertEqual(geom_s["homography_source"], "grass_stripes")
        src_s = geom_s["src_pts"]
        # Must recover asymmetric right-pan shift (NOT symmetric 0.12*w = 153.6px!)
        self.assertLess(float(src_s[0, 0]), 60.0, f"Zebra stripes x_tl should shift left, got {src_s[0, 0]}")

        # Uniform featureless green pitch -> graceful fallback_prior
        frame_flat = _render_synthetic_pitch_frame(
            vp_x=w * 0.5,
            vp_y=-1000.0,
            draw_white_lines=False,
            draw_zebra_stripes=False,
            w=w,
            h=h,
        )
        geom_f = detect_pitch_geometry_from_frame(frame_flat)
        self.assertEqual(geom_f["homography_source"], "fallback_prior")

    def test_3_silence_audit_catches_dead_air_across_unnarrated_middle_segment(self) -> None:
        payload_with_silent_middle = {
            "segments": [
                {
                    "id": "b1_intro",
                    "startTime": 0.0,
                    "duration": 3.0,
                    "director_data": {
                        "beatId": "b1_intro",
                        "audioTiming": {
                            "beat_start_s": 0.0,
                            "beat_end_s": 3.0,
                            "audio_start_s": 0.15,
                            "audio_end_s": 2.75,
                            "tts_dur_s": 2.60,
                            "is_climax_crowd_moment": False,
                        },
                    },
                },
                {
                    "id": "b2_silent_bridge",
                    "startTime": 3.0,
                    "duration": 2.5,
                    "director_data": {
                        "beatId": "b2_silent_bridge",
                        "audioTiming": {
                            "beat_start_s": 3.0,
                            "beat_end_s": 5.5,
                            "audio_start_s": 3.0,
                            "audio_end_s": 3.0,
                            "tts_dur_s": 0.0,  # UN-NARRATED MIDDLE SEGMENT!
                            "is_climax_crowd_moment": False,
                        },
                    },
                },
                {
                    "id": "b3_freeze",
                    "startTime": 5.5,
                    "duration": 4.0,
                    "director_data": {
                        "beatId": "b3_freeze",
                        "audioTiming": {
                            "beat_start_s": 5.5,
                            "beat_end_s": 9.5,
                            "audio_start_s": 5.65,
                            "audio_end_s": 9.25,
                            "tts_dur_s": 3.60,
                            "is_climax_crowd_moment": False,
                        },
                    },
                },
            ]
        }
        res = audit_payload_audio_sync_and_silence(payload_with_silent_middle)
        self.assertFalse(res["passed"], "Loophole! Silent intermediate segment should NOT hide 2.9s dead air!")
        self.assertGreaterEqual(float(res["max_silence_gap_s"]), 2.85)
        self.assertTrue(any("b1_intro->b3_freeze" in e for e in res["errors"]))

    def test_4_rendered_mp4_ffmpeg_silencedetect_flags_void_and_passes_clean_audio(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # (a) MP4 with a 1.05s dead-air void -> MUST FAIL!
            bad_mp4 = _write_mp4_with_audio_segments(
                td_p / "bad_void.mp4",
                [(1.8, True), (1.05, False), (1.8, True)],
            )
            r_bad = audit_rendered_mp4_silence(bad_mp4, max_silence_sec=0.65, max_climax_silence_sec=0.85)
            self.assertFalse(r_bad["passed"])
            self.assertGreaterEqual(float(r_bad["max_detected_silence_sec"]), 0.95)
            self.assertGreater(len(r_bad["violations"]), 0)

            # (b) MP4 with clean 0.35s breath pause -> MUST PASS!
            good_mp4 = _write_mp4_with_audio_segments(
                td_p / "clean.mp4",
                [(1.8, True), (0.35, False), (1.8, True)],
            )
            r_good = audit_rendered_mp4_silence(good_mp4, max_silence_sec=0.65, max_climax_silence_sec=0.85)
            self.assertTrue(r_good["passed"], f"Expected clean MP4 to pass, got: {r_good}")

            # (c) MP4 with 0.75s pause inside intentional climax crowd-roar window -> passes ONLY when climax_window_s covers it!
            climax_mp4 = _write_mp4_with_audio_segments(
                td_p / "climax_pause.mp4",
                [(1.8, True), (0.75, False), (1.8, True)],
            )
            r_no_win = audit_rendered_mp4_silence(climax_mp4, max_silence_sec=0.65, max_climax_silence_sec=0.85, climax_window_s=None)
            self.assertFalse(r_no_win["passed"])
            r_with_win = audit_rendered_mp4_silence(climax_mp4, max_silence_sec=0.65, max_climax_silence_sec=0.85, climax_window_s=(1.7, 2.7))
            self.assertTrue(r_with_win["passed"], f"Expected climax window pause to pass, got: {r_with_win}")


if __name__ == "__main__":
    unittest.main()
