# perfora — Algorithms

These are the original algorithms perfora must implement. They use only generic
numpy / scipy / scikit-image / OpenCV primitives. **No piano-roll-specific
library is permitted for any of this logic.** Pseudocode is illustrative; match
the behaviour, not the exact lines. Every numeric threshold named here lives in
`Config` (Architecture §8), not inline.

Axis convention throughout: **`u`** = travel/length axis (notes extend along
`u`); **`v`** = cross/width axis (lanes are spaced along `v`). After the source
stage, the image is oriented so `u` is the vertical (row) axis and `v` is the
horizontal (column) axis — pick one and keep it consistent; the rest of this doc
assumes **rows = u, columns = v**.

---

## 1. Deskew, crop, orient, calibrate (ImageSource)

Goal: from a raw scan that may be rotated, skewed, and surrounded by background,
produce a tight, axis-aligned `RollImage` plus a `Calibration`.

By default, `ImageSource` estimates the background colour from the median of
each BGR channel around the scan border. It measures each pixel's Euclidean
distance from that colour. Even with 8-bit channels the distance can reach
`255 × √3`, so `foreground_mask` uses a 16-bit histogram. It rescales the distance
image only if the maximum exceeds the histogram's range. OpenCV selects
and applies Otsu's threshold in the same integer bins. The original distance
must also exceed `min_dist` to reject background noise.

A single Otsu split can cut across a shaded sheet. For the crop,
`ImageSource` sets `follow_shading=True`. Grow the foreground through
connected pixels above the noise floor where the range of the 3×3 distance
bins is at most a quarter of the threshold and at most twice the noise
floor in the same units. This stops at a sharp change such as a scanner
rim. Include the one-pixel border lost to the neighbourhood check, still
requiring the original colour distance to exceed `min_dist`.

The largest connected region, with its holes filled, gives the paper outline
for deskewing and cropping. If no usable region is found, the quadrilateral
fallback below finds the page corners. Supplying `page_corners_px` skips both
detection steps and goes straight to the perspective warp.

```
function deskew_and_crop(raw_bgr, dpi, physical_width_mm):
    gray = to_gray(raw_bgr)
    # 1. Separate roll paper from background.
    #    Roll paper is a large, brighter, fairly uniform region.
    blur  = gaussian(gray, sigma≈2)
    edges = canny(blur, low, high)                 # or adaptive-threshold + close
    closed = morphological_close(edges, kernel)    # join the border into a loop

    # 2. Find the page quadrilateral = largest 4-corner contour by area.
    contours = find_contours(closed)
    quad = None
    for c in sort_by_area_desc(contours):
        approx = approx_poly_dp(c, eps=0.02*perimeter(c))
        if len(approx) == 4 and area(approx) > min_page_area_frac * image_area:
            quad = order_corners(approx)           # TL, TR, BR, BL
            break
    if quad is None:
        # Fallback: minAreaRect of the largest contour (handles rounded corners).
        quad = box_points(min_area_rect(largest_contour))

    # 3. Perspective-correct to a rectangle.
    w, h = estimate_rect_size(quad)                # from corner distances
    dst  = [[0,0],[w,0],[w,h],[0,h]]
    M    = get_perspective_transform(quad, dst)
    flat = warp_perspective(raw_bgr, M, (w, h))

    # 4. Orient so u is the long axis (rolls are long).
    if w > h: flat = rotate_90(flat)               # make rows=u the longer side
    gray_flat = to_gray(flat)

    # 5. Calibration.
    if dpi is not None:
        mm_per_px = 25.4 / dpi
        cal = Calibration(mm_per_px, mm_per_px, dpi, source="dpi")
    elif physical_width_mm is not None:
        mm_per_px_v = physical_width_mm / flat.width_px
        cal = Calibration(mm_per_px_v, mm_per_px_v, None, source="physical_width")
    else:
        cal = Calibration(1.0, 1.0, None, source="assumed")

    return RollImage(gray_flat, cal, provenance), color=flat
```

Notes:
- `order_corners` sorts the four points into a canonical TL/TR/BR/BL ordering
  (sum/diff-of-coordinates trick) so the warp is stable.
- The lane finder handles residual skew and sideways bends (§4.4). It needs
  the roll mask to measure a bend. The page-quad fallback has no such mask.

---

## 2. Preprocess / binarize (stage: preprocess)

The boolean `mask` is true at perforations. When the source supplies a roll
outline, only pixels inside it contribute to the threshold. Otherwise the
whole image is treated as paper.

Otsu returns the last dark histogram bin. Use the *upper edge* of that
bin as the first bright value. For an 8-bit scan each level has its own
bin. For floats, use the same 256 equal-width bins to compute and apply
the threshold. An empty or uniform sheet has no holes. `bright_holes`
and `dark_holes` explicitly select one side of this split.

In `auto`, start with the less common side as holes. Keep a global
threshold when the following checks pass.

- The difference in class means exceeds three times the sum of their
  standard deviations. Otherwise shading may have split the paper itself.
- The proposed holes reach either margin on at most half the paper rows,
  and both margins on at most half the rows containing candidates.
  A dense chord can reverse the minority rule. A shadow can cover a margin.

Before the margin check, look for a second group of fainter punches on
the paper side of the cut. Move the cut to the largest gap between
occupied levels on that side only if it spans at least ten grey levels
(scaled for normalised floats) and a majority remains paper. The gap must
also be wider than each of the two groups it separates. This helps reject
intermediate shades left by interpolation when aligning video frames.

If either check fails, run the local method below. The preprocess summary
reports the method used as `threshold_method`.

Use `adaptive` for uneven lighting. A long punch can fill a neighbourhood
along u. Across v, the paper to either side still gives a local reference.

1. Estimate noise from the median absolute difference between adjacent rows.
   Infer the polarity from the tails of the brightness differences around a
   local mean. When dense chords make the tails similar, check the side
   margins. A sparse scan may need a comparison of both polarities.
2. Smooth the image slightly. Normalise both the mean and the blur by the
   paper coverage so the scanner bed stays out of the estimate. Apply a
   horizontal top-hat filter, reversing the sign for dark holes. The opening
   estimates the local paper brightness. Exclude off-paper pixels from both
   the minimum and maximum filters.
3. Halve the filter radius while at least 95% of the original squared
   contrast above the noise cutoff remains. This keeps the window small
   enough to follow shading without assuming a lane pitch.
4. Threshold at 40% of the peak contrast in a 9×9 neighbourhood. Set a lower
   bound from the noise level and the spread of weak responses below an
   Otsu split of the contrast image. This helps suppress scanner stripes.
5. Require a brightness step on each side of a candidate run across v.
   A single shadow edge usually gives just one step.

All modes remove components smaller than `speckle_min_area_px` and apply a
square binary opening of side `opening_kernel_px` before hole extraction.

---

## 3. Hole extraction (stage: holes)

```
function extract_holes(mask, calibration, config):
    labels = label(mask)                                   # skimage.measure.label
    holes = []
    for r in regionprops(labels):
        area_mm2 = r.area * cal.mm_per_px_u * cal.mm_per_px_v
        if area_mm2 < config.min_hole_area_mm2: continue   # noise
        if area_mm2 > config.max_hole_area_mm2: continue   # tears / margins
        # Aspect / solidity gates reject torn edges and text strokes:
        if r.solidity < config.min_solidity: continue
        holes.append(Hole(bbox_px=r.bbox, centroid_px=r.centroid, area_px=r.area))
    return holes
```

With `hole_split_watershed` enabled, pad the mask with background before
computing the Euclidean distance transform. Select peaks at least
`hole_split_min_distance_px` apart inside each connected component. Keep
a single marker label per connected regional maximum. A flat ridge along a
slot is one maximum. A flat bridge that reaches higher values at its ends
isn't a maximum. Flood the negative distances inside the mask, remove
the padding and apply the same area and solidity checks to each region.

Hole centroids feed the lane-finder; hole bounding boxes (in `u`) feed note
assembly. Keep everything in pixels here; convert to mm only when leaving the
geometry stages.

---

## 4. Lane-finding: spacing auto-detection + assignment (stage: lanes) — CORE

This is the heart of perfora. We do **not** assume a roll standard; we measure
the lane pitch from the holes themselves.

### 4.1 Cross-axis density profile

Project hole presence onto the `v` (column) axis to expose the periodic lane
structure. Use centroids (robust to hole length) rather than raw pixels.

```
function v_density(holes, n_cols, config):
    d = zeros(n_cols)
    for h in holes:
        v = round(h.centroid_px.col)
        d[v] += 1                              # or += weight by hole u-length
    d = gaussian_smooth(d, sigma = config.density_sigma_px)
    return d                                   # 1-D signal with peaks at lane centres
```

### 4.2 Estimate the pitch (period of the comb)

With no supplied pitch or count, first give each hole one vote at its
centroid column, split linearly between neighbouring pixels. Skip components
wider than twice the median width in this vote and in the ambiguity check.
A video seam can span the roll and mimic a single punch on an intervening
lane. All components still reach note assembly.

Zero-pad the profile to at least eight times its length and search the FFT
within the configured frequency and spacing bounds. This samples peaks
between bins, where a harmonic may otherwise beat the fundamental. Require
a peak magnitude of at least 80% of the votes. Estimate the phase from the
circular mean and require at least 90% of centres within 0.2 pitches of a
line, spanning at least four occupied lines. Regress the original centroid
columns on the nearest indices and multiply the slope by the greatest common
divisor of the occupied index gaps. For example, gaps of 2, 4 and 2 give
twice the fitted pitch. Defer to the windowed estimate if the result is
outside the search bounds or no wider than a typical punch.

If that check fails, or a count is supplied, use the windowed estimate
(§4.4). Each window cross-checks autocorrelation and FFT on the length-weighted
profile. If no window works, try that profile over the whole roll.

When the two periods differ by a factor of two within `pitch_agree_tol`,
compare the magnitude of the mean complex phase of the same peaks at
each period. At twice the spacing, alternating peaks cancel. Counting
peaks within a quarter of a period can miss this when the estimated
phase falls midway between the two groups.

```
function estimate_pitch(d, config):
    # (a) Autocorrelation: first strong peak at non-zero lag = pitch.
    ac = autocorrelate(d - mean(d))            # scipy.signal.correlate, 'full', take >=0 lags
    ac[0:config.min_pitch_px] = -inf           # ignore trivial small lags
    lag_ac = argmax_local(ac[:config.max_pitch_px])

    # (b) FFT: dominant non-DC frequency -> period.
    P = abs(rfft(d - mean(d)))**2
    P[0:config.min_freq_bin] = 0
    k = argmax(P)
    lag_fft = len(d) / k

    # Agreement check; if they disagree badly, lower confidence / try comb-fit.
    if relative_diff(lag_ac, lag_fft) < config.pitch_agree_tol:
        pitch = mean(lag_ac, lag_fft); conf = high
    else:
        pitch, conf = refine_by_comb_fit(d, [lag_ac, lag_fft])   # §4.3
    return pitch, conf
```

After refinement, score a whole-roll estimate by the mean cosine of the
phase errors (§4.4), clipped to [0, 1]. The windowed fallback retains its
consistency score. For an automatic grid with the same alignment and
occupancy requirements as above, check two possibilities in order.

- If at most one distinct occupied lane has the less common index parity,
  twice the spacing could fit the rest.
- If the spacing is at least three median punch widths, a punch could fit
  midway between neighbouring lanes with half a width of clearance on each
  side. Half the spacing is a possibility even when those lanes are silent.

These are review heuristics. An in-range alternative caps grid confidence
at 0.5. Only the selected fit emits a review, including when testing curvature.
A supplied pitch or lane count bypasses the ambiguity check.

### 4.3 Phase / offset and a refined comb fit

Given a pitch, find the offset `v0` that best aligns a comb (regular grid of
positions) to the density peaks, then refine pitch+offset jointly.

```
function comb_fit(d, pitch0):
    best = None
    for phase in range(0, round(pitch0)):                 # try all offsets within one period
        centres = arange(phase, len(d), pitch0)
        score   = sum(d[round(c)] for c in centres)       # energy captured at comb teeth
        best = keep_max(best, (score, phase))
    v0 = best.phase
    # Local refinement of (pitch, v0) by maximizing captured energy (e.g. Nelder-Mead
    # over a small window), or by fitting peak positions with linear regression:
    peaks = detect_peaks(d, min_distance≈0.6*pitch0)
    idx   = round((peaks - v0) / pitch0)                  # nominal lane index per peak
    pitch, v0 = linregress(idx -> peaks).slope, .intercept   # peaks ≈ v0 + idx*pitch
    return pitch, v0
```

The linear regression of *measured peak position* against *nominal lane index* is
the key trick: it yields a sub-pixel pitch and offset and naturally averages out
per-lane jitter. `n_lanes` = number of comb teeth spanning the play area.

### 4.4 Residual skew and paper curvature

The windowed estimate is the median of estimates in overlapping bands
along `u`. Search small linear slopes by subtracting the drift from the hole
columns. For a whole-roll estimate, maximise the magnitude of the mean
complex phase at the measured frequency. This keeps subpixel positions
intact. Rounding the columns before scoring can introduce a spurious tilt,
especially on a small set of bands. Keep zero slope if the fitted drift
amounts to less than one pixel across the observed rows. This limits
extrapolation from a short band. For the fallback, use the strongest
comb fit on the density profile. A single slope can correct a tilt but
misses bends that change direction.

When `lane_curvature` is enabled and the source supplies a roll mask, try a
second fit. Measure the first and last paper columns on each nonempty row.
Keep rows within 7.5% of the median width, requiring at least 55% of rows
and 90% of hole centres in this part of the roll. Interpolate gaps, then
smooth the centre and width with a median filter followed by a Gaussian.
Skip the second fit when the centre barely moves or its standard deviation
is no greater than half that of the width. A defect on a single edge
can move the apparent centre by half the width change.

For each hole, map its cross-roll position into a grid centred on the
cropped image with the median paper width. All distances in this formula
use the same units.

```
v_fit = image_centre + (v_scan - paper_centre(u)) * median_width / paper_width(u)
```

The original and corrected fits use the same pitch search, residual skew
search and user overrides. Split the scan into four equal bands along
`u`. Fit on bands 1 and 3 and score on 2 and 4, then swap. Each half
needs at least six holes. The score is the mean of
`cos(2π × (v - v0) / pitch)` after residual skew correction. A centre
scores 1 and a point halfway between lanes scores −1. For this check the
grid extends past the outermost training holes, since another band may
use different lanes.

Require a score of at least 0.8 and an improvement of at least 0.02
over the original fit in both directions and on the complete scan. If
the original fit finds no pitch, the corrected fit still has to pass the
absolute threshold. With automatic pitch and count, reject a corrected
grid whose occupied indices all fall on a coarser grid. For example, a
half-pitch error puts every hole on an even lane and can score nearly 1.

### 4.5 Assign holes to lanes

A comb fit gives a phase modulo one pitch. By default we shift it so the first
used lane is lane 0. With only a known count, we fit the grid between the two
outermost used lanes. That assumes both edge lanes are in use.

A session's `lane_v0_mm` fixes the centre of lane 0 at `u = 0`, even if the
first few lanes are silent. A supplied pitch is kept exactly. Otherwise, with
a known count `N > 1`, we compare two spacings.

- the local comb fit, using the span from lane 0 to the holes to guard against
  doubling the pitch just because the margins are wide
- the distance from lane 0 to the rightmost peak divided by `N - 1`

The second fit assumes the last lane is in use. We take it if the first grid
extends beyond the scan or the second has a smaller mean squared distance to
the nearest valid lane. We measure distances in pitches and cap them at half
a pitch for this comparison so a stray hole has limited influence. The skew
search can slide the grid sideways, so we also check the original columns
against the fixed origin. We keep the skew correction only if it helps.

With a fixed origin and no count, the grid runs from lane 0 through the last
used lane, with at least one lane. Silent lanes beyond the last hole need an
explicit count.

Map each original centroid into the chosen grid, subtracting the fitted
linear drift exactly once. A hole outside the grid goes to the nearest
edge lane. If the absolute distance to the assigned lane exceeds
`lane_tol_frac * pitch`, note assembly flags the note for
`AMBIGUOUS_LANE` review.

Travel positions, hole boxes and the source image stay unchanged. For text
scope and note association, project the box at its middle row into the lane
grid. Keep the original box for OCR, display and export. Project the lane
and note overlays back onto the scan using the inverse map.

---

## 5. Note assembly (stage: notes)

Within each lane, perforations are runs along `u`. A single sustained note is one
run; chain-perforated rolls (a sustained note rendered as a dotted column of
holes) need small gaps bridged.

```
function assemble_notes(holes_by_lane, lane_model, calibration, config):
    notes = []
    for lane, hs in holes_by_lane.items():
        hs = sort_by_u(hs)
        runs = []
        cur  = None
        for h in hs:
            u0, u1 = to_mm_u(h.bbox.row_min), to_mm_u(h.bbox.row_max)
            if cur is None:
                cur = [u0, u1]
            elif u0 - cur[1] <= config.bridge_gap_mm:      # bridge small gaps
                cur[1] = max(cur[1], u1)
            else:
                runs.append(cur); cur = [u0, u1]
        if cur: runs.append(cur)
        for (u_start, u_end) in runs:
            conf = note_confidence(u_start, u_end, lane_model, holes)
            note = NoteEvent(lane, lane_model.v_center(lane), u_start, u_end, conf)
            notes.append(note)
            if note.length_mm < config.min_note_len_mm or conf < config.note_conf_min:
                review.add(SHORT_OR_NOISY_NOTE, ref=note, conf=conf)
    return notes
```

`bridge_gap_mm` defaults to a small fraction of pitch; expose it because chain
perforation spacing varies. Note confidence combines: edge sharpness of the run
endpoints, how cleanly the holes sat on the lane centre, and run-length
plausibility.

Lane → MIDI pitch mapping is **out of scope here**. If a standard is later
guessed/supplied, a separate optional pass fills `NoteEvent.pitch`.

---

## 6. Slit-scan video reconstruction (VideoSource) — CORE

Reconstruction measures how the roll moves between consecutive frames.
Repeated hole patterns make feature-based panorama stitching unreliable.
Instead, sample the centre row of each frame as the paper passes the camera.

Apply the Hann window to two temporary arrays. Some OpenCV builds apply a
window passed to `phaseCorrelate` in place when the input needs no padding.
That can darken the sampled rows and apply the window twice to the next
reference frame. The optical-flow fallback also needs the original pixels.

Zero-pad the windowed arrays on the bottom and right to even transform sizes.
An odd transform can put the correlation peak half a pixel away from the
centre even for two identical frames. For an axis of length `n`, use
`2 * cv2.getOptimalDFTSize((n + 1) // 2)`. Padding stays out of the strip and
its calibration.

```
function reconstruct(video, config):
    frames = iter_frames(video)
    prev = to_gray(crop(next(frames), roi))
    strip_rows = [centre_row(prev)]
    accumulated_shift = signed_travel = lateral_shift = 0.0
    for frame in frames:
        g = to_gray(crop(frame, roi))
        (dv, du), response = phase_correlate(windowed(prev), windowed(g))
        if response < config.min_corr_response:
            (du, dv) = optical_flow_translation(prev, g)
        signed_travel += du
        lateral_shift += dv
        accumulated_shift += abs(du)
        while accumulated_shift >= 1.0:
            strip_rows.append(correct_lateral(centre_row(g), lateral_shift))
            accumulated_shift -= 1.0
        prev = g
    if len(strip_rows) < 2:
        raise VideoReconstructionError
    return orient_rows(stack(strip_rows), travel, signed_travel)
```

With `travel="auto"`, the sign of the total displacement sets the row order.
The accumulator uses the magnitude of each step. A fast frame can contribute
the same row more than once, and reversing the feed can duplicate a stretch
of the roll. A clip with fewer than two frames or less than one pixel of
accumulated travel raises `VideoReconstructionError`.

Each emitted row represents one pixel of travel along `u`. For a supplied
`physical_width_mm`, divide by the width of the original region of interest
in pixels to get the scale on both axes. A supplied `dpi` takes precedence.

---

## 7. Text scope classification + timeline association

### 7.1 Scope (scope.py)

Each detected box (converted to mm) is classified by **where** it sits relative
to the play area. The play area is the `v`-band spanned by the lane model;
margins are outside it; header/footer are the leading/trailing `u`-bands.

```
function classify_scope(bbox_mm, lane_model, roll_len_mm, config):
    in_play_v = lane_model.v_min - m <= bbox.v_center <= lane_model.v_max + m
    if not in_play_v:
        return GLOBAL_MARGIN
    if bbox.u1 < config.header_frac * roll_len_mm:  return GLOBAL_HEADER
    if bbox.u0 > (1 - config.footer_frac) * roll_len_mm: return GLOBAL_FOOTER
    return TIMELINE
```

Boxes near a band boundary get `UNCERTAIN_SCOPE` review items.

### 7.2 Association (associate.py)

A `TIMELINE` box annotates the notes it spans along `u`.

```
function associate(text_region, notes, config, curve):
    box = text_region.bbox_mm
    if curve is present:
        box = curve.lane_box(box)
    u0, u1 = box.u_span
    pad = config.assoc_pad_mm                         # small tolerance
    hits = [i for i,n in enumerate(notes)
            if n.u_end_mm >= u0 - pad and n.u_start_mm <= u1 + pad]
    if config.assoc_lane_aware:
        hits = [i for i in hits if box.v0 - pad <= notes[i].v_center_mm <= box.v1 + pad]
    text_region.associated_note_ids = tuple(hits)
    return text_region
```

The text stage uses the same overlap test for manually added timeline boxes
and boxes moved to the timeline. On a curved roll, map the box at its middle
row before comparing it with lane centres. Keep the saved box in scan
coordinates. Moving a box to a global scope clears its links.

---

## 8. Confidence & review rules (review/queue.py)

A single place builds `ReviewItem`s so thresholds stay consistent:

- **Text:** `confidence < config.ocr_conf_min` → `LOW_OCR_CONFIDENCE`; a box with
  no recognizer output → `DETECTED_NOT_RECOGNIZED`; handwriting almost always
  lands here more than print — that is expected and is the point of the queue.
- **Grid** — one `AMBIGUOUS_PITCH` item for `("lane_model", 0)` if an
  alternative spacing survives §4.2 and the grid hasn't been accepted.
- **Lanes:** absolute residual above `lane_tol_frac * pitch_mm` → `AMBIGUOUS_LANE`.
- **Notes:** below min length or low endpoint sharpness → `SHORT_OR_NOISY_NOTE`.
- **Scope:** box within `config.scope_edge_mm` of a band boundary →
  `UNCERTAIN_SCOPE`.

De-duplicate by `(reason, ref_kind, ref_id)`. An item references a note,
a text region or the whole lane grid. Review never blocks the pipeline.
