"""Tests for real-scan handling: background-keyed segmentation, bed-through and
dark holes, cone leader, and residual-skew drift on long rolls."""

from __future__ import annotations

import numpy as np
import perfora
import pytest
from perfora.sources.image_source import ImageSource
from perfora.utils.imaging import (
    background_color,
    deskew_angle_from_region,
    foreground_mask,
    largest_filled_region,
)

from tests.fixtures.synth import RollSpec, render_realistic


def _match(recovered: list, gt: list, tol_mm: float = 2.0) -> int:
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


def test_realistic_clean_roll_with_cone() -> None:
    spec = RollSpec(cone_leader_mm=25.0, n_lanes=20, noise=4.0)
    bgr, gt = render_realistic(spec)
    img = ImageSource(bgr, dpi=spec.dpi).to_roll_image()
    assert img.roll_mask is not None  # roll was isolated by background-keying

    doc = perfora.process(ImageSource(bgr, dpi=spec.dpi))
    assert abs(doc.lane_model.pitch_mm - spec.pitch_mm) / spec.pitch_mm < 0.01
    assert _match(doc.notes, gt.notes) == len(gt.notes)
    # the white cone corners must NOT become spurious holes/notes
    assert len(doc.notes) <= len(gt.notes) + 1


def test_realistic_dark_holes() -> None:
    # dark background -> perforations show dark; the "hole = background-coloured
    # inside the roll" rule must handle this too
    spec = RollSpec(
        cone_leader_mm=20.0,
        n_lanes=18,
        noise=4.0,
        background_bgr=(30, 30, 30),
        material_bgr=(180, 130, 90),
    )
    bgr, gt = render_realistic(spec)
    doc = perfora.process(ImageSource(bgr, dpi=spec.dpi))
    assert abs(doc.lane_model.pitch_mm - spec.pitch_mm) / spec.pitch_mm < 0.02
    assert _match(doc.notes, gt.notes) >= 0.98 * len(gt.notes)


def test_realistic_long_skewed_roll() -> None:
    # a long roll with skew: residual after the coarse deskew is mopped up by the
    # lane-stage skew refinement, so end-of-roll notes stay in the right lane
    nlan = 20
    # notes span the full body length (below the cone) so end-of-roll drift is
    # what is being tested
    notes = [(i % nlan, 40.0 + i * 6.0, 44.0 + i * 6.0) for i in range(38)]
    spec = RollSpec(
        cone_leader_mm=25.0,
        n_lanes=nlan,
        roll_length_mm=290.0,
        dpi=300.0,
        skew_deg=2.5,
        noise=4.0,
        notes=notes,
    )
    bgr, gt = render_realistic(spec)
    doc = perfora.process(ImageSource(bgr, dpi=spec.dpi))
    assert abs(doc.lane_model.pitch_mm - spec.pitch_mm) / spec.pitch_mm < 0.02
    assert _match(doc.notes, gt.notes) >= len(gt.notes) - 1


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_foreground_mask_keeps_high_colour_distances_distinct(
    dtype: type[np.uint8] | type[np.uint16],
) -> None:
    # The middle pixels are 255 and just over 256 from black at 8 bits.
    # Wrapping or clipping at the channel maximum groups them with white.
    bgr = np.zeros((10, 1, 3), dtype=dtype)
    bgr[1:3] = (255, 0, 0)
    bgr[3:5] = (255, 23, 0)
    bgr[5:] = 255
    bgr *= np.iinfo(dtype).max // 255

    mask = foreground_mask(bgr, np.zeros(3))

    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask[:, 0], [False] * 5 + [True] * 5)


def test_foreground_mask_excludes_the_whole_otsu_threshold_bin() -> None:
    # Grey 20 is 34.64 from black. It belongs to the background bin 34.
    gray = np.array([[0, 20, 100]], dtype=np.uint8)
    mask = foreground_mask(gray, np.zeros(3))
    np.testing.assert_array_equal(mask, [[False, False, True]])


def test_foreground_mask_rejects_noise_at_the_default_minimum() -> None:
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    assert not foreground_mask(bgr, np.zeros(3)).any()
    bgr[1:3, 1:3] = (18, 0, 0)
    assert not foreground_mask(bgr, np.zeros(3)).any()


def test_foreground_mask_respects_fractional_min_distance() -> None:
    # Both nonzero distances fall in bin 18, on opposite sides of 18.5.
    bgr = np.array([[(0, 0, 0), (18, 3, 0), (18, 6, 0)]], dtype=np.uint8)
    mask = foreground_mask(bgr, np.zeros(3), min_dist=18.5)
    np.testing.assert_array_equal(mask, [[False, False, True]])


@pytest.mark.parametrize(("bed", "rim", "paper"), [(0, 50, 200), (255, 205, 55)])
def test_high_contrast_crop_excludes_scanner_rim(
    bed: int, rim: int, paper: int
) -> None:
    scan = np.full((150, 120, 3), bed, dtype=np.uint8)
    scan[10:-10, 10:-10] = rim
    scan[25:-25, 20:-20] = paper

    img = ImageSource(scan, physical_width_mm=40.0).to_roll_image()

    assert img.gray.shape == (100, 80)
    assert img.calibration.mm_per_px_v == 0.5


def test_shaded_paper_keeps_its_width_inside_a_scanner_rim() -> None:
    scan = np.full((500, 340, 3), 60, dtype=np.uint8)
    scan[10:-10, 10:-10] = 90
    # The global split falls within this ramp. Only the sharp steps at
    # the rim and the edge of the paper are real boundaries.
    ramp = np.linspace(115, 305, 260).clip(0, 255).astype(np.uint8)
    scan[40:-40, 40:-40] = ramp[None, :, None]

    img = ImageSource(scan, physical_width_mm=52.0).to_roll_image()

    assert img.gray.shape == (420, 260)
    assert img.calibration.mm_per_px_v == pytest.approx(0.2)
    np.testing.assert_array_equal(img.gray[210], ramp)


def test_segmentation_isolates_colored_roll_on_white() -> None:
    spec = RollSpec(cone_leader_mm=25.0, n_lanes=16)
    bgr, _gt = render_realistic(spec)
    bg = background_color(bgr)
    assert np.allclose(bg, [255, 255, 255], atol=5)  # white background detected
    region = largest_filled_region(foreground_mask(bgr, bg))
    # the roll occupies a sensible chunk of the frame and is the single blob
    assert 0.3 < region.mean() < 0.95


def test_deskew_angle_recovers_known_skew() -> None:
    spec = RollSpec(cone_leader_mm=25.0, n_lanes=16, skew_deg=2.0)
    bgr, _gt = render_realistic(spec)
    region = largest_filled_region(foreground_mask(bgr, background_color(bgr)))
    angle = deskew_angle_from_region(region)
    assert abs(angle - 2.0) < 0.5  # measured skew is close to the applied 2 deg
