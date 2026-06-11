"""Reproducible frame epochs and exposure-integration samples."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .models import ExposureConfig, TimelineConfig


@dataclass(frozen=True)
class FrameTiming:
    index: int
    start_utc: datetime
    midpoint_utc: datetime
    end_utc: datetime
    exposure_s: float
    sample_times: tuple[datetime, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True)
class ObservationTimeline:
    frames: tuple[FrameTiming, ...]
    mode: str
    duration_s: float


def _parse_utc(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as error:
        raise ValueError(f"invalid timeline start_epoch_utc: {value!r}") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _integration_samples(
    start: datetime,
    exposure_s: float,
    count: int,
    rule: str,
) -> tuple[tuple[datetime, ...], tuple[float, ...]]:
    if rule == "midpoint":
        offsets = tuple((index + 0.5) * exposure_s / count for index in range(count))
        weights = tuple(1.0 / count for _ in range(count))
    else:
        offsets = tuple(index * exposure_s / (count - 1) for index in range(count))
        raw = [0.5, *([1.0] * (count - 2)), 0.5]
        total = sum(raw)
        weights = tuple(value / total for value in raw)
    return (
        tuple(start + timedelta(seconds=offset) for offset in offsets),
        weights,
    )


def _frame_exposures(
    exposure: ExposureConfig,
    timeline: TimelineConfig,
) -> tuple[float, ...]:
    if exposure.mode == "sweep":
        if timeline.frame_count is not None and timeline.frame_count != len(
            exposure.seconds
        ):
            raise ValueError("timeline frame_count conflicts with exposure sweep")
        return exposure.seconds
    if exposure.mode == "sequence":
        if timeline.frame_count is not None and timeline.frame_count != len(
            exposure.seconds
        ):
            raise ValueError("timeline frame_count conflicts with exposure sequence")
        return exposure.seconds
    if timeline.frame_count is not None:
        return tuple(exposure.seconds[0] for _ in range(timeline.frame_count))
    return exposure.seconds


def build_timeline(
    exposure: ExposureConfig,
    timeline: TimelineConfig,
) -> ObservationTimeline:
    """Build frame timing from normalized exposure and timeline configuration."""

    start_zero = _parse_utc(timeline.start_epoch_utc)
    exposures = _frame_exposures(exposure, timeline)
    cadence_s = (
        float(timeline.cadence_s)
        if timeline.cadence_s is not None
        else max(exposures)
    )

    if (
        timeline.duration_s is not None
        and timeline.frame_count is None
        and exposure.mode == "scalar"
    ):
        generated = []
        index = 0
        while index * cadence_s + exposures[0] <= timeline.duration_s + 1e-12:
            generated.append(exposures[0])
            index += 1
        exposures = tuple(generated)
        if not exposures:
            raise ValueError("timeline duration does not contain a complete exposure")

    frames = []
    previous_end: datetime | None = None
    for index, exposure_s in enumerate(exposures):
        offset_s = 0.0 if exposure.mode == "sweep" else index * cadence_s
        start = start_zero + timedelta(seconds=offset_s)
        end = start + timedelta(seconds=exposure_s)
        if (
            previous_end is not None
            and start < previous_end
            and not timeline.allow_overlap
            and exposure.mode != "sweep"
        ):
            raise ValueError(
                "timeline exposure overlap requires allow_overlap=true"
            )
        samples, weights = _integration_samples(
            start,
            exposure_s,
            timeline.integration_samples,
            timeline.integration_rule,
        )
        frames.append(
            FrameTiming(
                index=index,
                start_utc=start,
                midpoint_utc=start + timedelta(seconds=exposure_s / 2.0),
                end_utc=end,
                exposure_s=exposure_s,
                sample_times=samples,
                weights=weights,
            )
        )
        previous_end = end

    duration_s = max(
        (frame.end_utc - start_zero).total_seconds() for frame in frames
    )
    if (
        timeline.duration_s is not None
        and timeline.frame_count is not None
        and abs(duration_s - timeline.duration_s) > 1e-6
    ):
        raise ValueError(
            "timeline duration_s is inconsistent with frame_count, cadence, and exposure"
        )
    return ObservationTimeline(tuple(frames), exposure.mode, duration_s)
