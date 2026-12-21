# Changelog

All notable changes to perfora are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). While perfora is
pre-1.0, the public API may still change between minor versions.

## [Unreleased]

### Fixed

- Automatic perforation detection now checks the global threshold against
  the paper margins and uses local contrast when the split is unreliable.
  It also checks for a second group of fainter punches. Global modes
  keep each histogram bin intact. The preprocess preview reports
  `threshold_method`. Replaying a session can change its mask and notes.
- Optional watershed splitting keeps separate punches near the crop edge
  and counts a flat ridge along a long slot as one seed. A thin bridge
  between two slots no longer seeds a third region.

- The fallback pitch estimator could double the spacing on a noisy profile
  when the peaks fell just inside the tolerance on both sides of a line.
  It now checks whether alternating peaks cancel at the longer period.

- Automatic lane finding could choose half the spacing and skip every
  other lane, or miss short punches between long ones. It now checks the
  spacing across the roll. When two spacings still look plausible, the
  `lanes` preview shows the alternative and a single `ambiguous_pitch`
  review points to the grid. Older readers that only recognise the
  previous review reasons can't read files containing this new reason.

- Automatic cropping uses the full range of colour distances and applies
  Otsu's threshold in the same bins used to compute it. It follows gradual
  shading on the paper while excluding sharp scanner rims, which could
  throw off `--physical-width-mm`.
- Video registration could darken the reconstructed strip or report motion
  on a paused roll. Phase correlation now uses separate buffers with
  even dimensions. The sampler and optical-flow fallback read the original
  frames.
- A session now keeps `lane_v0_mm` at the supplied position, including
  `0.0`, when the first lanes are silent. With a known count it also checks
  whether the last visible lane is really the last lane before fitting the
  spacing to it. Replaying an older snapshot with an explicit origin can
  change lane numbers. Saved roll documents are unchanged.
- `binarization_mode="adaptive"` now compares perforations with nearby
  paper for both bright and dark holes. Previously a detected roll outline
  caused this mode to use a single global threshold. Without an outline it
  could classify blank paper as holes. The default is still `"auto"`.
- Adding a timeline box or changing its scope on a curved roll now uses the
  same lane coordinates as the text detector when linking it to notes.

### Changed

- **`CLAUDE.md` is now `AGENTS.md`.** The project contract is tool-agnostic, so
  it lives under the name every coding agent looks for; `CLAUDE.md` is a short
  pointer to it plus the few Claude Code-specific notes. References in
  `CONTRIBUTING.md`, the PR template, `ci.yml` and two source files follow.
- **Documentation rewritten in plainer language.** README, `CONTRIBUTING.md`,
  the glossary, the output-format walkthrough and the quickstart notebook say the
  same things with less polish and fewer flourishes. No behaviour, defaults or
  option names changed. `AGENTS.md` now documents the tone these files are
  written in, so it stays consistent.

### Added

- The lane finder can follow rolls that bend sideways when both paper edges
  are visible. It checks the fit on separate sections of the roll. Lane and
  note previews follow the bend, and text stays linked to the nearby lanes.
  Set `lane_curvature=False` in `Config` or a session to turn the check off.
- **Pull-request workflow.** All work now reaches `main` through a pull request;
  `scripts/install-git-hooks.sh` installs a `pre-push` hook that refuses direct
  pushes to `main` (with a documented single-push override). GitHub's own branch
  protection needs a paid plan for a private repository, so the hook stands in
  for it until the repository is public — the workflow is identical either way.
- **Dependabot auto-merge** for patch and minor updates
  (`.github/workflows/dependabot-auto-merge.yml`): a labelling job reads the
  update type from Dependabot's metadata, and a second job merges the pull
  request once the CI workflow has succeeded for that commit. Major updates
  still wait for a human.

## [0.1.0] — 2026-07-26

The first release: the full scan/video → notes → text pipeline, its native
lossless format, the batch CLI, and the on-ramps (sample roll, notebook,
container) that make it usable without a Python toolchain.

### Added

- **First-run examples.** A bundled synthetic sample roll with known ground
  truth (25 lanes, 3.0 mm pitch, 34 notes, 300 dpi) and a guided quickstart
  notebook, copied out with the new `perfora sample [DIR]` subcommand. The roll
  is regenerated deterministically by `scripts/make_sample_roll.py`.
- **`perfora-notebook`** — starts a local Jupyter server on the quickstart
  notebook, for users who would rather not work in a terminal. Requires the new
  `notebook` extra; without it, it explains how to install it instead of failing
  with a traceback.
- **Container image** (`ghcr.io/perfora-project/perfora`) with the pipeline, the
  examples and Tesseract preinstalled. Its default command is the notebook
  server; every other entry point is available by naming it after the image.
- `perfora --version` / `-V`.
- Documentation: a plain-language [glossary](https://perfora.readthedocs.io/en/latest/glossary.html) and a field-by-field
  [walkthrough of the output file](https://perfora.readthedocs.io/en/latest/output.html).
- Project infrastructure: CI (lint, strict typing, tests on Linux/macOS/Windows
  and Python 3.11–3.14, a core-install-only job, an OCR-extras job, a wheel
  smoke test, and a docs build with warnings as errors), tag-driven GitHub
  releases, container builds, CodeQL, Dependabot, issue and pull-request
  templates, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, and
  `CITATION.cff`.

### The pipeline itself

- **Sources** — flat scans and videos normalise to one canonical `RollImage`,
  with content-based type detection (libmagic) and a graceful fallback to
  extension matching. Oversized scans are downscaled before warping, with the
  calibration adjusted so millimetres stay correct.
- **Geometry** — background-keyed segmentation, deskewing, hole detection (with
  optional watershed splitting of touching perforations), *measured* lane finding
  (never an assumed standard), and note assembly with confidence.
- **Known lane count** as ground truth (`--lanes N` / `Config.n_lanes`):
  octave-corrects a mis-locked pitch and anchors exactly N equally-spaced lanes
  between the outermost used lanes.
- **Text** — detector/recognizer protocols with offline backends (contour
  detection, optional Tesseract, TrOCR, EasyOCR), scope classification
  (`global_header`, `global_footer`, `global_margin`, `timeline`) and association
  of timeline text with the notes it spans.
- **Model and I/O** — millimetre-based dataclasses, a `Calibration` recording the
  px↔mm relationship, a review queue for everything uncertain, and a lossless
  `native-json` reader/writer behind a format registry.
- **Pipeline surfaces** — one-shot `perfora.process`, a stepwise `Session` with
  per-stage previews and overrides, and a batch CLI (`process`, `convert`,
  `formats`, `sample`) with numbered stage previews and verbose narration.

### Fixed

- **Windows: source-type sniffing no longer risks crashing the interpreter.**
  python-magic needs a `libmagic` DLL it does not ship, and loading an
  incompatible one (Git for Windows installs one) faults the process rather than
  raising `ImportError`, which no `except` can recover from. perfora now skips
  the sniffing path on Windows and uses its documented extension fallback;
  `PERFORA_USE_LIBMAGIC=1` opts back in for anyone who has installed a
  known-good libmagic.

### Changed

- **License is now Apache-2.0** (previously AGPL-3.0), with a `NOTICE` file — a
  permissive license with an explicit patent grant fits research software that is
  meant to be adopted and cited. The project has had a single author, so no
  contributor consent was required.
- Package metadata: PEP 639 license expression, classifiers, keywords, and
  project URLs; the repository now lives at `perfora-project/Perfora` and all
  links point there.

[Unreleased]: https://github.com/perfora-project/Perfora/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/perfora-project/Perfora/releases/tag/v0.1.0
