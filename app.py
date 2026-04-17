from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import streamlit as st


APP_ROOT = Path(__file__).resolve().parent
SRC_DIR = APP_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from animate_fish import run_pipeline  # noqa: E402


RUNS_DIR = APP_ROOT / "app_outputs"
DEFAULT_EXAMPLES = {
    "fish": APP_ROOT / "inputs" / "raw_dolphin.jpg",
    "ray": APP_ROOT / "inputs" / "raw_ray.png",
    "octopus": APP_ROOT / "inputs" / "raw_octopus_clean.png",
}

CREATURE_LABELS = {
    "fish": "Dolphin / fish",
    "ray": "Stingray",
    "octopus": "Octopus",
}


def create_run_dir() -> Path:
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_input(run_dir: Path, filename: str, content: bytes) -> Path:
    target = run_dir / filename
    target.write_bytes(content)
    return target


def render_auto_detection(result: dict[str, object]) -> None:
    auto_detection = result.get("auto_detection")
    if not auto_detection:
        return

    scores = auto_detection.get("scores", {})
    if scores:
        st.write("Auto-detection scores")
        st.json(scores)


def render_outputs(result: dict[str, object]) -> None:
    resolved_creature = str(result.get("creature", "unknown"))
    animation_path = Path(result["animation"])
    segmented_path = Path(result["segmented"])
    warped_path = Path(result["warped"])
    manifest_path = Path(result["manifest"])

    st.success(f"Detected creature: {CREATURE_LABELS.get(resolved_creature, resolved_creature)}")
    st.image(str(animation_path), caption="Final animation", use_container_width=True)
    st.download_button(
        "Download GIF",
        data=animation_path.read_bytes(),
        file_name=animation_path.name,
        mime="image/gif",
        use_container_width=True,
    )

    with st.expander("Show pipeline debug images"):
        tab_warped, tab_segmented, tab_debug = st.tabs(["Warped", "Segmented", "Debug"])

        with tab_warped:
            st.image(str(warped_path), caption="1_warped.png", use_container_width=True)

        with tab_segmented:
            st.image(str(segmented_path), caption="2_segmented.png", use_container_width=True)
            st.download_button(
                "Download segmented PNG",
                data=segmented_path.read_bytes(),
                file_name=segmented_path.name,
                mime="image/png",
                use_container_width=True,
            )

        with tab_debug:
            for debug_key in [
                "registered_template",
                "registered_silhouette",
                "template_mask",
                "grabcut_mask",
            ]:
                if debug_key in result:
                    debug_path = Path(result[debug_key])
                    if debug_path.exists():
                        st.image(str(debug_path), caption=debug_path.name, use_container_width=True)

            render_auto_detection(result)
            st.download_button(
                "Download manifest.json",
                data=manifest_path.read_bytes(),
                file_name=manifest_path.name,
                mime="application/json",
                use_container_width=True,
            )
            st.json(
                {
                    "requested_creature": result.get("requested_creature"),
                    "resolved_creature": result.get("creature"),
                    "segmentation": result["segmentation"],
                    "auto_detection": result.get("auto_detection"),
                    "warped": str(warped_path),
                    "segmented": str(segmented_path),
                    "animation": str(animation_path),
                    "manifest": str(manifest_path),
                }
            )


def main() -> None:
    st.set_page_config(page_title="Sketch Factory V8 Demo", page_icon="🌊", layout="wide")

    st.title("Sketch Factory: Water World V8")
    st.caption(
        "Upload a coloring sheet or take a photo. "
        "Creature type is always auto-detected from the scan before animation."
    )

    with st.sidebar:
        st.header("Demo controls")
        background = st.selectbox("GIF background", ["transparent", "black", "green"], index=0)
        frames = st.slider("Frames", min_value=20, max_value=40, value=30, step=5)
        fps = st.slider("FPS", min_value=8, max_value=20, value=15, step=1)
        padding = st.slider("Crop padding", min_value=8, max_value=40, value=20, step=2)
        input_source = st.radio("Input source", ["Upload file", "Take photo", "Built-in example"], index=0)

        st.markdown("**Built-in examples:**")
        st.markdown("`raw_dolphin.jpg`")
        st.markdown("`raw_ray.png`")
        st.markdown("`raw_octopus_clean.png`")

    uploaded_file = None
    camera_file = None
    if input_source == "Upload file":
        uploaded_file = st.file_uploader("Upload drawing", type=["png", "jpg", "jpeg"], accept_multiple_files=False)
    elif input_source == "Take photo":
        st.info(
            "On a phone, open this Streamlit page in the browser and allow camera access. "
            "Camera capture works best over HTTPS, so Streamlit Community Cloud is ideal."
        )
        camera_file = st.camera_input("Take a photo of the coloring sheet")

    file_name: str | None = None
    file_bytes: bytes | None = None

    if input_source == "Built-in example":
        example_key = st.selectbox(
            "Example",
            ["fish", "ray", "octopus"],
            format_func=lambda x: CREATURE_LABELS[x],
            index=0,
        )
        example_path = DEFAULT_EXAMPLES[example_key]
        file_name = example_path.name
        file_bytes = example_path.read_bytes()
        st.info(f"Using built-in example: `{file_name}`")
    elif uploaded_file is not None or camera_file is not None:
        active_file = uploaded_file if uploaded_file is not None else camera_file
        if uploaded_file is not None:
            file_name = uploaded_file.name
        else:
            file_name = f"camera_capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        file_bytes = active_file.getvalue()
        st.info("Auto-detect from scan is enabled.")

    if file_bytes is not None:
        st.image(file_bytes, caption="Input image", use_container_width=True)

    if st.button("Animate character", type="primary", use_container_width=True, disabled=file_bytes is None):
        run_dir = create_run_dir()
        input_path = save_input(run_dir, file_name or "upload.jpg", file_bytes or b"")

        with st.spinner("Processing drawing and building animation..."):
            try:
                result = run_pipeline(
                    input_path=input_path,
                    creature="auto",
                    outputs_dir=run_dir,
                    frame_count=frames,
                    fps=fps,
                    padding=padding,
                    background=background,
                )
            except Exception as exc:
                st.error(f"Pipeline failed: {exc}")
                return

        render_outputs(result)

    with st.expander("Local run instructions"):
        st.code(
            "\n".join(
                [
                    "pip install -r requirements.txt",
                    "streamlit run app.py",
                ]
            ),
            language="bash",
        )


if __name__ == "__main__":
    main()
