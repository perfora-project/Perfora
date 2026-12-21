"""Phase 3 DoD tests: slit-scan video reconstruction on synthetic clips."""

from __future__ import annotations

import cv2
import numpy as np
import perfora
import pytest
from numpy.typing import NDArray
from perfora.config import Config
from perfora.errors import VideoReconstructionError
from perfora.sources.image_source import ImageSource
from perfora.sources.video_source import VideoSource, _translation, reconstruct

from tests.fixtures.synth import RollSpec, synth_video


def _light(dpi: float = 150.0) -> RollSpec:
    # smaller/faster than the default so phaseCorrelate over frames stays quick
    return RollSpec(dpi=dpi, roll_length_mm=80.0, n_lanes=12)


def _match(recovered: list, gt: list, tol_mm: float = 1.5) -> int:
    matched = 0
    for g in gt:
        for n in recovered:
            if (
                n.lane == g.lane
                and abs(n.u_start_mm - g.u_start_mm) < tol_mm
                and abs(n.u_end_mm - g.u_end_mm) < tol_mm
            ):
                matched += 1
                break
    return matched


# Even and odd Fourier grids, both with and without OpenCV's usual padding.
_FRAME_SHAPES = [(96, 128), (97, 127), (75, 125), (73, 121)]


@pytest.mark.parametrize(("h", "w"), _FRAME_SHAPES)
def test_registration_preserves_frames(h: int, w: int) -> None:
    rng = np.random.default_rng(432)
    prev = rng.integers(30, 240, (h, w), dtype=np.uint8).astype(np.float32)
    cur = np.roll(prev, (-3, 2), axis=(0, 1))
    before = prev.copy(), cur.copy()
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)

    du, dv = _translation(prev, cur, window, Config().min_corr_response)

    np.testing.assert_array_equal(prev, before[0])
    np.testing.assert_array_equal(cur, before[1])
    assert (du, dv) == pytest.approx((-3.0, 2.0), abs=0.15)


def test_optical_flow_sees_original_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate a build that modifies both inputs during phase correlation.
    def weak_phase(
        a: NDArray[np.float32], b: NDArray[np.float32], window: NDArray | None = None
    ) -> tuple[tuple[float, float], float]:
        a.fill(0)
        b.fill(0)
        return (0.0, 0.0), 0.0

    monkeypatch.setattr(cv2, "phaseCorrelate", weak_phase)
    prev = np.random.default_rng(432).uniform(30, 240, (96, 128)).astype(np.float32)
    cur = np.roll(prev, (-3, 2), axis=(0, 1))
    window = cv2.createHanningWindow((128, 96), cv2.CV_32F)

    du, dv = _translation(prev, cur, window, Config().min_corr_response)

    assert (du, dv) == pytest.approx((-3.0, 2.0), abs=0.15)


@pytest.mark.parametrize(("h", "w"), _FRAME_SHAPES)
def test_stationary_texture_has_no_travel(h: int, w: int) -> None:
    frame = np.random.default_rng(432).integers(30, 240, (h, w), dtype=np.uint8)
    with pytest.raises(VideoReconstructionError, match="no travel"):
        VideoSource([frame] * 25).to_roll_image()


@pytest.mark.parametrize(("h", "w"), _FRAME_SHAPES)
def test_moving_slit_preserves_pixels_and_travel(h: int, w: int) -> None:
    rng = np.random.default_rng(321)
    paper = rng.integers(10, 245, (h + 24, w), dtype=np.uint8)
    # Float32 greyscale ROIs can be views into caller-owned frames.
    frames = [
        np.pad(paper[pos : pos + h], 2).astype(np.float32) for pos in range(0, 25, 3)
    ]

    strip = reconstruct(frames, roi=(2, 2, w, h), travel="auto", config=Config())

    # The initial row plus 24 px of travel, allowing one row of rounding.
    assert strip.shape[0] == pytest.approx(25, abs=1)
    np.testing.assert_array_equal(strip[0], paper[h // 2])
    np.testing.assert_array_equal(strip[-1], paper[h // 2 + 24])
    for i, frame in enumerate(frames):
        np.testing.assert_array_equal(frame[2:-2, 2:-2], paper[i * 3 : i * 3 + h])


# The 160 x 360 frames at 203.2 dpi need no padding before phase correlation.
@pytest.mark.parametrize("dpi", [150.0, 203.2])
def test_video_reconstruction_matches_flat(dpi: float) -> None:
    spec = _light(dpi)
    frames, flat_bgr, gt = synth_video(spec, base_speed_px=1.0)
    doc_flat = perfora.process(ImageSource(flat_bgr, dpi=spec.dpi))
    doc_vid = perfora.process(VideoSource(frames, dpi=spec.dpi))

    # same lane geometry
    assert doc_vid.lane_model.n_lanes == doc_flat.lane_model.n_lanes
    pitch_err = abs(doc_vid.lane_model.pitch_mm - doc_flat.lane_model.pitch_mm)
    assert pitch_err / doc_flat.lane_model.pitch_mm < 0.02
    # all GT notes recovered from the reconstructed strip, no ghosting blow-up
    assert _match(doc_vid.notes, gt.notes) == len(gt.notes)
    assert len(doc_vid.notes) <= len(gt.notes) + 2


@pytest.mark.parametrize("regime", ["bright_holes", "dark_holes"])
def test_adaptive_threshold_on_a_shaded_video(regime: str) -> None:
    spec = _light(203.2)
    spec.illumination = 0.4
    spec.regime = regime
    frames, _, truth = synth_video(spec, base_speed_px=1.5)
    session = perfora.Session(VideoSource(frames, dpi=spec.dpi))
    session.apply_override(binarization_mode="adaptive")
    doc = session.run_all()
    assert not session.preview("lanes").summary["curvature_corrected"]
    assert doc.lane_model.n_lanes == spec.n_lanes
    assert _match(doc.notes, truth.notes) == len(doc.notes) == len(truth.notes)


def test_variable_speed_no_u_distortion() -> None:
    spec = _light()
    frames, _flat, gt = synth_video(
        spec, base_speed_px=1.2, speed_jitter=0.6, seed=3
    )
    doc = perfora.process(VideoSource(frames, dpi=spec.dpi))
    # variable feed speed must not distort the u scale: pitch stays correct and
    # note u-extents still match ground truth
    assert abs(doc.lane_model.pitch_mm - spec.pitch_mm) / spec.pitch_mm < 0.02
    assert _match(doc.notes, gt.notes) >= 0.98 * len(gt.notes)


def test_lateral_wobble_corrected() -> None:
    spec = _light()
    frames, _flat, gt = synth_video(spec, base_speed_px=1.0, wobble_px=3.0)
    doc = perfora.process(VideoSource(frames, dpi=spec.dpi))
    assert abs(doc.lane_model.pitch_mm - spec.pitch_mm) / spec.pitch_mm < 0.03
    assert _match(doc.notes, gt.notes) >= 0.98 * len(gt.notes)


class _CancelAfter:
    """Progress reporter that requests cancellation after ``k`` frames."""

    def __init__(self, k: int) -> None:
        self.k = k
        self.done = 0

    def on_stage_start(self, stage: str, total: int | None = None) -> None:
        return None

    def on_progress(self, stage: str, done: int, total: int) -> None:
        self.done = done

    def on_stage_end(self, stage: str, result: object) -> None:
        return None

    def cancelled(self) -> bool:
        return self.done >= self.k


def test_video_cancellation() -> None:
    spec = _light()
    frames, _flat, _gt = synth_video(spec, base_speed_px=1.0)
    full = reconstruct(frames, roi=None, travel="auto", config=Config())
    partial = reconstruct(
        frames,
        roi=None,
        travel="auto",
        config=Config(),
        progress=_CancelAfter(50),
    )
    # cancellation stops reconstruction cleanly and early
    assert partial.shape[0] < full.shape[0]
    assert partial.shape[1] == full.shape[1]
