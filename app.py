"""
Web UI for the Video Editing Agent.

Run with:
    streamlit run app.py

Upload media, type your rough idea, hit "Edit it" — the agent inventories
your files, plans the edit with the LLM, renders it, and plays the result
in the browser.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="AI Video Editor", page_icon="🎬", layout="centered")

INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")

st.title("🎬 AI Video Editor")
st.caption(
    "Drop your clips and images below, describe the vibe, and the LLM agent "
    "plans and renders the final cut — transitions, captions, pacing and all. "
    "💡 Tip: give files descriptive names (beach_sunset.mp4, first_steps.mp4) — "
    "the agent reads the names to understand what each clip shows."
)

# ---------------------------------------------------------------- sidebar --

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Upload** videos / images (and an mp3 if you want music)\n"
        "2. **Describe** the edit you want — or leave it blank and the agent "
        "chooses the style itself\n"
        "3. The LLM (Groq API) inventories the media and writes an edit plan\n"
        "4. MoviePy renders it deterministically\n\n"
        "Reuse is allowed: the same clip can appear several times with "
        "different trims, intercut for rhythm."
    )
    if not OUTPUT_DIR.exists():
        OUTPUT_DIR.mkdir(exist_ok=True)
    if OUTPUT_DIR.joinpath("output.mp4").exists():
        if st.button("🗑 Clear current output"):
            OUTPUT_DIR.joinpath("output.mp4").unlink(missing_ok=True)
            st.rerun()

# ------------------------------------------------------------------ upload --

uploaded = st.file_uploader(
    "Upload media (video, images, music)",
    type=["mp4", "mov", "mkv", "webm", "avi", "jpg", "jpeg", "png", "webp",
          "mp3", "wav", "m4a"],
    accept_multiple_files=True,
)

if uploaded:
    INPUT_DIR.mkdir(exist_ok=True)
    for f in uploaded:
        dest = INPUT_DIR / f.name
        if dest.exists() and dest.stat().st_size == f.size:
            continue  # already saved
        with open(dest, "wb") as out:
            out.write(f.getbuffer())
    st.success(f"{len(uploaded)} file(s) in input/: " +
               ", ".join(f.name for f in uploaded))
else:
    if INPUT_DIR.exists() and any(INPUT_DIR.iterdir()):
        st.info("Using files already in input/: " +
                ", ".join(p.name for p in sorted(INPUT_DIR.iterdir())))
    else:
        st.info("No media yet — upload some clips to begin.")

idea = st.text_area(
    "Your rough idea / instructions (optional)",
    placeholder='e.g. "punchy trailer, fast cuts, end on the sunset, add captions"',
)

if st.button("🎬 Edit it", type="primary", disabled=not (uploaded or (INPUT_DIR.exists() and any(INPUT_DIR.iterdir())))):
    INPUT_DIR.mkdir(exist_ok=True)

    # persist the idea where video_agent reads it
    if idea.strip():
        (INPUT_DIR / "idea.txt").write_text(idea.strip())
    else:
        (INPUT_DIR / "idea.txt").unlink(missing_ok=True)  # no stale ideas

    log = st.empty()
    lines = []
    proc = subprocess.Popen(
        [sys.executable, "video_agent.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for raw in proc.stdout:
        clean = raw.rstrip()
        if not clean or clean.startswith(("chunk:", "frame_index")):
            continue
        lines.append(clean)
        log.code("\n".join(lines[-12:]), language=None)

    proc.wait()
    out_path = OUTPUT_DIR / "output.mp4"

    if proc.returncode == 0 and out_path.exists():
        log.success("Render complete!")
        st.video(str(out_path))
        with open(out_path, "rb") as f:
            st.download_button("⬇ Download output.mp4", f.read(),
                               file_name="output.mp4",
                               mime="video/mp4")
    else:
        st.error(f"Agent failed (exit {proc.returncode}). See log above. "
                 "Is GROQ_API_KEY set in the environment where streamlit runs?")
