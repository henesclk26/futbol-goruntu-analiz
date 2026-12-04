"""Veri sözleşmeleri ve türetilmiş özellik (property) testleri."""

from __future__ import annotations

import numpy as np
import supervision as sv

from football_analytics.schemas import (
    ClassId,
    DetectionDataKey,
    FrameAnalysis,
    MatchAnalysis,
    MediaInfo,
    TeamId,
    TeamPossession,
)


def test_class_and_team_enums() -> None:
    assert int(ClassId.BALL) == 0
    assert int(ClassId.GOALKEEPER) == 1
    assert int(ClassId.PLAYER) == 2
    assert int(ClassId.REFEREE) == 3
    assert int(TeamId.UNKNOWN) == -1
    assert int(TeamId.TEAM_A) == 0
    assert int(TeamId.TEAM_B) == 1


def test_team_possession_percentages() -> None:
    empty = TeamPossession()
    assert empty.team_a_pct == 0.0
    assert empty.team_b_pct == 0.0

    pos = TeamPossession(team_a_frames=60, team_b_frames=40, unknown_frames=25)
    assert pos.team_a_pct == 60.0
    assert pos.team_b_pct == 40.0


def test_match_analysis_end_to_end_fps() -> None:
    info = MediaInfo(
        path="sample.mp4",
        media_type="video",
        width=1280,
        height=720,
        fps=30.0,
        frame_count=30,
        duration_sec=1.0,
    )
    frames = [
        FrameAnalysis(frame_idx=i, timestamp_sec=i / 30.0, detections=sv.Detections.empty())
        for i in range(30)
    ]
    analysis = MatchAnalysis(
        media_info=info,
        pitch_length_m=105.0,
        pitch_width_m=68.0,
        frames=frames,
        stage1_elapsed_sec=1.0,
        stage2_elapsed_sec=0.5,
        total_elapsed_sec=1.5,
    )
    assert analysis.end_to_end_fps == 20.0


def test_supervision_detections_data_keys() -> None:
    det = sv.Detections(
        xyxy=np.array([[10, 20, 50, 120]], dtype=np.float32),
        confidence=np.array([0.92], dtype=np.float32),
        class_id=np.array([int(ClassId.PLAYER)], dtype=np.int32),
        data={
            DetectionDataKey.TEAM_ID: np.array([int(TeamId.TEAM_A)], dtype=np.int32),
            DetectionDataKey.PITCH_XY: np.array([[52.5, 34.0]], dtype=np.float32),
        },
    )
    assert len(det) == 1
    assert det.data[DetectionDataKey.TEAM_ID][0] == int(TeamId.TEAM_A)
