# Local setup

Windows and Python 3.12 are the tested target. Install uv, then run:

```powershell
uv sync --locked
uv run python scripts/setup_models.py
uv run python scripts/setup_assets.py --download
```

No images are stored in Git, including accessory images. Asset setup explicitly downloads only the credited hat artwork, verifies hashes, and creates local derivatives. These images remain ignored by Git.

Model setup explicitly downloads two versioned MediaPipe model files. Dependency
and model acquisition need an internet connection; photo analysis and rendering
run locally. Optional diffusion has its separate environment and download script.

Put your own photo in `raw/`, then run (replace `photo.jpg` with its filename):

```powershell
uv run python -m christmas_hats.preview_detection raw/photo.jpg
uv run python -m christmas_hats.preview_masks raw/photo.jpg
uv run python -m christmas_hats.preview_hats
.\launch.bat
```

Review the detection/protection previews before editing. Automatic masks and fit
are conservative starting points; reviewed team-specific tuning is not bundled.
The current prototype prepares a photograph with these commands; browser upload
and a general onboarding wizard are not implemented.
If preparing a different photo, retain old work as a saved project and use a clean
outputs directory or a separate checkout; old fitted profiles are source-specific.

The browser listens only on loopback. Personal inputs, generated outputs, projects,
model weights and environments are excluded from Git. Model download tools do not
receive photos. Viewing or attaching photographs in an AI chat is separate from
this local application's processing.

Tests use synthetic images and do not require personal photographs or model weights:

```powershell
uv run --locked pytest -q
```

Read THIRD_PARTY_NOTICES.md for the accessory-art restrictions, and README.md for the project story and preservation limits.
