from datetime import datetime, timedelta, timezone

import pytest

from dart_sim.config import load_config
from dart_sim.models import ExposureConfig, TimelineConfig
from dart_sim.timeline import build_timeline


START = "2022-09-26T23:14:00Z"


def test_scalar_exposure_with_frame_count_uses_cadence_equations():
    timeline = build_timeline(
        ExposureConfig((0.1,), mode="scalar"),
        TimelineConfig(
            start_epoch_utc=START,
            cadence_s=0.25,
            frame_count=3,
        ),
    )

    assert len(timeline.frames) == 3
    assert timeline.frames[1].start_utc - timeline.frames[0].start_utc == timedelta(
        seconds=0.25
    )
    assert timeline.frames[2].end_utc - timeline.frames[2].start_utc == timedelta(
        seconds=0.1
    )
    assert timeline.duration_s == pytest.approx(0.6)


def test_exposure_sequence_assigns_one_exposure_per_frame():
    timeline = build_timeline(
        ExposureConfig((0.01, 0.02, 0.03), mode="sequence"),
        TimelineConfig(start_epoch_utc=START, cadence_s=0.05),
    )

    assert [frame.exposure_s for frame in timeline.frames] == [0.01, 0.02, 0.03]
    assert timeline.duration_s == pytest.approx(0.13)


def test_exposure_sweep_repeats_the_same_epoch():
    timeline = build_timeline(
        ExposureConfig((0.001, 0.01, 0.1), mode="sweep"),
        TimelineConfig(start_epoch_utc=START),
    )

    assert len({frame.start_utc for frame in timeline.frames}) == 1
    assert timeline.duration_s == pytest.approx(0.1)


def test_overlapping_sequence_is_rejected_unless_enabled():
    exposure = ExposureConfig((0.1,), mode="scalar")
    with pytest.raises(ValueError, match="overlap"):
        build_timeline(
            exposure,
            TimelineConfig(
                start_epoch_utc=START,
                cadence_s=0.05,
                frame_count=2,
            ),
        )

    timeline = build_timeline(
        exposure,
        TimelineConfig(
            start_epoch_utc=START,
            cadence_s=0.05,
            frame_count=2,
            allow_overlap=True,
        ),
    )
    assert len(timeline.frames) == 2


def test_midpoint_samples_and_weights_are_normalized():
    timeline = build_timeline(
        ExposureConfig((0.12,), mode="scalar"),
        TimelineConfig(
            start_epoch_utc=START,
            integration_samples=3,
            integration_rule="midpoint",
        ),
    )
    frame = timeline.frames[0]

    offsets = [(sample - frame.start_utc).total_seconds() for sample in frame.sample_times]
    assert offsets == pytest.approx([0.02, 0.06, 0.10])
    assert sum(frame.weights) == pytest.approx(1.0)


def test_trapezoidal_samples_include_exposure_endpoints():
    timeline = build_timeline(
        ExposureConfig((0.12,), mode="scalar"),
        TimelineConfig(
            start_epoch_utc=START,
            integration_samples=3,
            integration_rule="trapezoidal",
        ),
    )
    frame = timeline.frames[0]

    assert frame.sample_times[0] == frame.start_utc
    assert frame.sample_times[-1] == frame.end_utc
    assert frame.weights == pytest.approx((0.25, 0.5, 0.25))


def test_duration_only_emits_only_complete_exposures():
    timeline = build_timeline(
        ExposureConfig((0.1,), mode="scalar"),
        TimelineConfig(
            start_epoch_utc=START,
            cadence_s=0.15,
            duration_s=0.41,
        ),
    )

    assert len(timeline.frames) == 3
    assert timeline.frames[-1].end_utc <= datetime(
        2022, 9, 26, 23, 14, tzinfo=timezone.utc
    ) + timedelta(seconds=0.41)


def test_inconsistent_frame_count_and_duration_fails_at_microsecond_tolerance():
    with pytest.raises(ValueError, match="duration"):
        build_timeline(
            ExposureConfig((0.1,), mode="scalar"),
            TimelineConfig(
                start_epoch_utc=START,
                cadence_s=0.2,
                frame_count=3,
                duration_s=0.500002,
            ),
        )


def test_timeline_configuration_loads_from_mapping():
    config = load_config(
        {
            "timeline": {
                "start_epoch_utc": START,
                "cadence_s": 0.2,
                "frame_count": 4,
                "on_frame_error": "continue",
            }
        }
    )

    assert config.timeline.start_epoch_utc == START
    assert config.timeline.frame_count == 4
    assert config.timeline.on_frame_error == "continue"


@pytest.mark.parametrize("value", ["skip", "ignore", "fail_frame"])
def test_on_frame_error_accepts_only_continue_or_fail_run(value):
    with pytest.raises(ValueError, match="on_frame_error"):
        TimelineConfig(on_frame_error=value)
