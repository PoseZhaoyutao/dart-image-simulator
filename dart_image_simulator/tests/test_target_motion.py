"""Image-plane motion: with attitude fixed, a target drifts via velocity.

The backend ``fixed_pixel`` model integrates velocity/acceleration from a fixed
reference epoch. These tests pin the contract the GUI relies on: cross-frame
drift requires the reference epoch to be anchored to the timeline start (which
the workbench injects automatically when any motion term is non-zero).
"""

from dart_sim import Simulator, prepare_config


def _scene(targets, frame_count=3):
    return prepare_config(
        {
            "dimensions": [64, 64],
            "exposure_ms": 10,
            "seed": 1,
            "timeline": {
                "start_epoch_utc": "2022-09-26T23:14:00Z",
                "cadence_s": 1.0,
                "frame_count": frame_count,
            },
            "targets": targets,
        }
    )


def test_velocity_drifts_target_across_frames_with_anchored_epoch():
    cfg = _scene(
        [
            {
                "name": "M",
                "model": "fixed_pixel",
                "x": 10.0,
                "y": 10.0,
                "signal_electrons": 5000.0,
                "velocity_x_px_s": 5.0,
                "velocity_y_px_s": 2.0,
                "reference_epoch_utc": "2022-09-26T23:14:00Z",
            }
        ]
    )
    res = Simulator(cfg).run()
    xs = [f.targets[0].x for f in res.frames]
    ys = [f.targets[0].y for f in res.frames]
    # 5 px/s and 2 px/s at 1 s cadence -> linear drift across frames
    assert xs[1] > xs[0] and xs[2] > xs[1]
    assert ys[1] > ys[0] and ys[2] > ys[1]
    assert abs((xs[2] - xs[0]) - 10.0) < 0.1
    assert abs((ys[2] - ys[0]) - 4.0) < 0.1


def test_zero_velocity_target_is_static():
    cfg = _scene(
        [
            {
                "name": "S",
                "model": "fixed_pixel",
                "x": 20.0,
                "y": 20.0,
                "signal_electrons": 5000.0,
            }
        ]
    )
    res = Simulator(cfg).run()
    xs = [round(f.targets[0].x, 4) for f in res.frames]
    assert len(set(xs)) == 1  # no drift without a velocity term


def test_acceleration_curves_the_track():
    cfg = _scene(
        [
            {
                "name": "A",
                "model": "fixed_pixel",
                "x": 5.0,
                "y": 5.0,
                "signal_electrons": 5000.0,
                "velocity_x_px_s": 1.0,
                "acceleration_x_px_s2": 2.0,
                "reference_epoch_utc": "2022-09-26T23:14:00Z",
            }
        ],
        frame_count=3,
    )
    res = Simulator(cfg).run()
    xs = [f.targets[0].x for f in res.frames]
    # x(t) = 5 + 1*t + 0.5*2*t^2 ; t ~ 0,1,2 -> 5, 6.5, 11 (plus sub-frame offset)
    step1 = xs[1] - xs[0]
    step2 = xs[2] - xs[1]
    assert step2 > step1  # accelerating, so the second step is larger
