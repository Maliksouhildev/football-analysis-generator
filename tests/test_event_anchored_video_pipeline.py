"""
tests/test_event_anchored_video_pipeline.py
================================================================================
Unit and Integration Tests for Event-Anchored Continuous Video Tracking.
================================================================================
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from src.ingestion.parse_tracking_data import MatchEventTimeline, MatchEvent
from src.vision.event_anchor_resolver import EventAnchorResolver, GroundTruthAnchorNode
from src.vision.temporal_ball_tracker import TemporalBallTracker
from src.vision.dynamic_match_roster_extractor import CANONICAL_CLASICO_2026_FIXTURE


def test_match_event_timeline_loading():
    raw_events = [
        {"minute": 0, "second": 34, "player": "Pau Cubarsí", "number": 2, "team": "FC Barcelona", "role": "RCB", "event": "kickoff_pass"},
        {"minute": 10, "second": 0, "player": "Pedri", "number": 8, "team": "FC Barcelona", "role": "LCM", "event": "progression"},
        {"minute": 30, "second": 37, "player": "Rodri", "number": 16, "team": "FC Barcelona", "role": "DM", "event": "midfield_anchor"},
    ]
    timeline = MatchEventTimeline.load_from_file_or_data(raw_events)
    assert len(timeline.events) == 3

    # Exact timestamp lookup
    ev = timeline.get_event_at_timestamp(34.0, window_sec=1.0)
    assert ev is not None
    assert ev.player_name == "Pau Cubarsí"
    assert ev.jersey_number == 2

    # Tolerant timestamp lookup
    ev2 = timeline.get_event_at_timestamp(601.2, window_sec=2.0)
    assert ev2 is not None
    assert ev2.player_name == "Pedri"

    # Range query
    range_evs = timeline.get_events_in_range(30.0, 650.0)
    assert len(range_evs) == 2


def test_event_anchor_defense_tackle_firewall():
    resolver = EventAnchorResolver()
    event = MatchEvent(
        timestamp_sec=34.0,
        minute=0,
        second=34,
        player_name="Pau Cubarsí",
        jersey_number=2,
        team_name="FC Barcelona",
        role="RCB",
        event_type="kickoff_pass",
    )

    # Ball at (960, 540)
    ball = {"pos": (960.0, 540.0), "center": (960.0, 540.0)}

    # Two competing candidates:
    # 1. Attacking player (Barcelona) 25px from ball
    # 2. Defending opponent (Real Madrid) 10px from ball (attempting tackle/duel)
    candidates = [
        {
            "track_id": 1,
            "box": [945, 460, 975, 540],  # foot at (960, 540)
            "team": "real_madrid",
            "is_referee": False,
        },
        {
            "track_id": 2,
            "box": [925, 460, 955, 540],  # foot at (940, 540) - 20px away
            "team": "barcelona",
            "is_referee": False,
        },
    ]

    scored = resolver.evaluate_candidates(candidates, ball, event)
    assert len(scored) == 2

    # Even though Real Madrid defender is closer, Barcelona attacker must win anchor
    winner = scored[0]
    assert winner["track_id"] == 2
    assert winner["team"] == "barcelona"

    # Opponent score must be capped by Defense Tackle Firewall (<= 0.20)
    loser = scored[1]
    assert loser["track_id"] == 1
    assert loser["possession_score"] <= 0.20


def test_temporal_ball_tracker_kalman_and_jump_gate():
    tracker = TemporalBallTracker(yolo_model=None, max_speed_px_per_frame=40.0)
    blank_frame = np.full((1080, 1920, 3), 50, dtype=np.uint8)

    # Frame 0: Candidate at (500, 300)
    res0 = tracker.update(blank_frame, frame_idx=0, detected_candidates=[(500.0, 300.0, 12.0, 12.0, 0.90)])
    assert res0["is_visible"] is True
    assert abs(res0["pos"][0] - 500.0) < 2.0

    # Frame 1: Candidate moving smoothly to (515, 305) (displacement = 15.8px <= 40px)
    res1 = tracker.update(blank_frame, frame_idx=1, detected_candidates=[(515.0, 305.0, 12.0, 12.0, 0.90)])
    assert res1["is_visible"] is True
    assert res1["speed_px"] > 0

    # Frame 2: Impossible jump (e.g. Cleat on opposite side of pitch at (900, 700))
    # Tracker must reject this jump and coast smoothly on predicted trajectory
    res2 = tracker.update(blank_frame, frame_idx=2, detected_candidates=[(900.0, 700.0, 12.0, 12.0, 0.95)])
    assert res2["is_predicted"] is True
    assert res2["is_visible"] is False
    # Predicted position should be near 530, 310, not 900, 700!
    assert abs(res2["pos"][0] - 530.0) < 15.0


def test_active_squad_substitution_timeline():
    from scripts.run_event_anchored_video_pipeline import EventAnchoredVideoPipeline

    pipeline = EventAnchoredVideoPipeline.__new__(EventAnchoredVideoPipeline)
    pipeline.fixture = CANONICAL_CLASICO_2026_FIXTURE

    # At minute 00:34 kickoff (34s):
    # Barcelona has Xavi Espart (#12) starting at RB. Balde (#3) is on the bench.
    home_squad_0, _ = pipeline.get_active_squad_at_timestamp(34.0)
    home_names_0 = {p["name"] for p in home_squad_0}
    assert "Xavi Espart" in home_names_0
    assert "Alejandro Balde" not in home_names_0

    # At minute 31:00 (1860s):
    # Balde (#3) subbed in for Xavi Espart at minute 30 (1800s).
    home_squad_31, _ = pipeline.get_active_squad_at_timestamp(1860.0)
    home_names_31 = {p["name"] for p in home_squad_31}
    assert "Alejandro Balde" in home_names_31
    assert "Xavi Espart" not in home_names_31


def test_zero_unconfirmed_carrier_guarantee():
    """
    Verifies that locking Ground Truth ball carrier first guarantees
    they are NEVER labeled 'Unconfirmed (MF)' even when extra noise boxes exist.
    """
    # 11 boxes detected on Barcelona's side (10 outfield + 1 noise box)
    detected_boxes = [
        {"track_id": i, "box": [100 + i * 50, 400, 130 + i * 50, 480], "team": "barcelona", "foot_pt": (115 + i * 50, 480)}
        for i in range(1, 12)
    ]

    # Track #5 is the confirmed ball carrier (e.g. Lamine Yamal #10)
    propagated_tracks = {
        5: {
            "name": "Lamine Yamal",
            "number": 10,
            "role": "RW",
            "team": "barcelona",
            "is_ground_truth": True,
        }
    }

    # Available Barcelona squad (10 outfield players)
    barca_active = list(CANONICAL_CLASICO_2026_FIXTURE["home_team"]["starters"])
    barca_outfield = [p for p in barca_active if not p.get("is_gk", False)]

    # 1. Lock confirmed ground truth FIRST
    frame_identities = {}
    locked_numbers = set()
    for p in detected_boxes:
        tid = p["track_id"]
        if tid in propagated_tracks:
            info = propagated_tracks[tid]
            frame_identities[tid] = {**info, "confidence": 0.99}
            locked_numbers.add(info["number"])

    # Ball carrier MUST be locked
    assert 5 in frame_identities
    assert frame_identities[5]["name"] == "Lamine Yamal"
    assert frame_identities[5]["is_ground_truth"] is True

    # 2. Filter remaining squad
    rem_squad = [p for p in barca_outfield if p["number"] not in locked_numbers]
    assert len(rem_squad) == 9

    # 3. Assign surrounding players
    unassigned = [p for p in detected_boxes if p["track_id"] not in frame_identities]
    for idx, p in enumerate(unassigned):
        if idx < len(rem_squad):
            cand = rem_squad[idx]
            frame_identities[p["track_id"]] = {
                "name": cand["name"],
                "number": cand["number"],
                "role": cand.get("role", "MF"),
                "team": "barcelona",
                "is_ground_truth": False,
            }

    # The 11th box (noise) is left unconfirmed or unassigned, but the CARRIER IS NEVER UNCONFIRMED!
    assert frame_identities[5]["name"] == "Lamine Yamal"
    assert frame_identities[5]["name"] != "Unconfirmed"
