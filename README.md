# Water World Demo

Water World Demo is a self-contained Streamlit application for turning a photographed coloring sheet into a short animated GIF.

The demo is built around three creature classes:
- fish
- ray
- octopus

The application always auto-detects the creature from the scanned page before segmentation and animation.

## What It Does

The pipeline takes a drawing sheet photo, aligns it with ArUco markers, detects the creature type, extracts the colored character from the paper background, and exports an animated GIF together with debug artifacts.

## Demo Features

- Streamlit UI for upload, camera capture, and built-in examples
- Automatic page alignment from ArUco markers
- Automatic creature detection from the warped scan
- Creature-specific animation logic
- Debug outputs for warped input, masks, segmentation, and manifest metadata
- Streamlit Community Cloud friendly project layout

## Project Structure

```text
water_world_demo/
├── app.py
├── requirements.txt
├── .streamlit/
│   └── config.toml
├── inputs/
│   ├── raw_dolphin.jpg
│   ├── raw_ray.png
│   └── raw_octopus_clean.png
├── ground_truth/
│   └── ... template sheets ...
└── src/
    └── animate_fish.py
```

## How It Works

1. The app receives an uploaded image, a camera capture, or a built-in example.
2. The pipeline detects four ArUco markers and warps the page into a normalized view.
3. The warped scan is matched against template sheets to infer the creature class.
4. The character is segmented from the paper background.
5. A creature-specific deformation model generates animation frames.
6. The frames are exported as a GIF and saved together with debug artifacts.

## Requirements

- Python 3.10 or newer is recommended
- A camera or uploaded image of a printed sheet with visible ArUco markers
- Enough local memory for OpenCV, `rembg`, and `onnxruntime`

## Local Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local Streamlit URL in your browser after startup.

## Built-in Test Inputs

The repository ships with example inputs that should resolve to the following classes:

- `raw_dolphin.jpg` -> `fish`
- `raw_ray.png` -> `ray`
- `raw_octopus_clean.png` -> `octopus`

## Automated Checks

The repository includes lightweight unit tests for animation frame generation and background composition.

Run them locally with:

```bash
python -m unittest discover -s tests
```

## Streamlit Community Cloud Deployment

If this project is pushed as its own repository, use:

- Main file: `app.py`
- Requirements file: `requirements.txt`

If this project lives inside a larger repository, point Streamlit to:

- Main file: `water_world_demo/app.py`
- Requirements file: `water_world_demo/requirements.txt`

## Current Limitations

- The alignment stage expects four visible ArUco markers on the sheet
- The demo is optimized for the three bundled creature classes only
- Segmentation quality depends on photo quality, shadows, and marker visibility
- The pipeline is still implemented as one large module in `src/animate_fish.py`

## Why This Repository Looks the Way It Does

This repository is intentionally packaged as a portable demo build:

- source code
- built-in input samples
- template sheets
- Streamlit configuration

Generated outputs are written to `app_outputs/` and are ignored by Git.
