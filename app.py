"""
Web UI for the Video Editing Agent.

Run with:
    streamlit run app.py

Upload media, type your rough idea, hit "Edit it" — the agent inventories
your files, plans the edit with the LLM, renders it, and plays the result
in the browser.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="AI Video Editor", page_icon="🎬", layout="centered")

INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")

# ---- resolve API key: env var > st.secrets > nothing ----
def _get_api_key() -> str:
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return ""

GROQ_API_KEY = _get_api_key()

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
        "4. ffmpeg renders it deterministically\n\n"
        "Reuse is allowed: the same clip can appear several times with "
        "different trims, intercut for rhythm."
    )

    st.divider()
    if GROQ_API_KEY:
        st.success("Groq API key loaded ✓")
    else:
        st.error("No GROQ_API_KEY found")
        st.markdown(
            "Set it in `.streamlit/secrets.toml`:\n"
            "```toml\nGROQ_API_KEY = \"gsk_...\"\n```\n"
            "Or on Streamlit Cloud: **Settings → Secrets**"
        )

    st.divider()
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
    # Track what we've already saved this session so a rerun (e.g. after
    # rename) doesn't re-write original files and undo the rename.
    if "saved_files" not in st.session_state:
        st.session_state.saved_files = {}
    for f in uploaded:
        sig = (f.name, f.size)
        if sig in st.session_state.saved_files:
            continue          # already written this session, skip
        dest = INPUT_DIR / f.name
        if not dest.exists():  # file may have been renamed; don't overwrite
            with open(dest, "wb") as out:
                out.write(f.getbuffer())
        st.session_state.saved_files[sig] = True
    st.success(f"{len(uploaded)} file(s) uploaded — " +
               ", ".join(f.name for f in uploaded))
else:
    if INPUT_DIR.exists() and any(INPUT_DIR.iterdir()):
        st.info("Using files already in input/: " +
                ", ".join(p.name for p in sorted(INPUT_DIR.iterdir())))
    else:
        st.info("No media yet — upload some clips to begin.")

# ----------------------------------------------------------- rename panel --

MEDIA_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".jpg", ".jpeg",
             ".png", ".webp", ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".bmp"}

media_files = ([p for p in sorted(INPUT_DIR.iterdir())
                if p.suffix.lower() in MEDIA_EXT]
               if INPUT_DIR.exists() else [])

if media_files:
    with st.expander("🗂 Manage files (rename so the agent knows content, remove what you don't want)",
                     expanded=len(media_files) < 8):
        st.caption("The LLM never sees your video — the file NAME is what it "
                    "plans from. e.g. `VID_20240312.mp4` → `sunset_beach.mp4`. "
                    "Removed files are deleted from input/.")
        new_names = {}
        for p in media_files:
            col1, col2, col3 = st.columns([1, 2, 0.3])
            col1.code(p.name)
            new_names[p] = col2.text_input(
                "new name (no extension)", value=p.stem,
                key=f"rename_{p.name}", label_visibility="collapsed",
                placeholder="descriptive name, words separated by _")
            if col3.button("✕", key=f"del_{p.name}", help=f"Remove {p.name}"):
                p.unlink()
                st.cache_data.clear()
                st.rerun()

        if st.button("Apply renames"):
            used, applied = set(), []
            for old, new in new_names.items():
                new = (new or old.stem).strip().replace(" ", "_")
                if not new or new == old.stem:
                    continue
                target, i = INPUT_DIR / f"{new}{old.suffix.lower()}", 1
                base = target
                while target.exists() or target.stem in used:
                    i += 1
                    target = INPUT_DIR / f"{base.stem}_{i}{base.suffix}"
                old.rename(target)
                used.add(target.stem)
                applied.append(f"{old.name} → {target.name}")
            if applied:
                st.success("Renamed:\n" + "\n".join(f"• {a}" for a in applied))
                st.rerun()
            else:
                st.info("Nothing to rename.")

        _, _, col_all = st.columns([1, 1, 1])
        if col_all.button("🗑 Remove ALL media", help="Deletes every media file in input/"):
            for p in media_files:
                p.unlink()
            st.session_state.pop("saved_files", None)
            st.rerun()

idea = st.text_area(
    "Your rough idea / instructions (optional)",
    placeholder='e.g. "punchy trailer, fast cuts, end on the sunset, add captions"',
)

api_key = GROQ_API_KEY

if st.button("🎬 Edit it", type="primary",
             disabled=not api_key or not (uploaded or (INPUT_DIR.exists() and any(
                 p for p in INPUT_DIR.iterdir() if p.suffix.lower() in MEDIA_EXT)))):
    if not api_key:
        st.error("No Groq API key — set it in .streamlit/secrets.toml or as env var.")
        st.stop()
    INPUT_DIR.mkdir(exist_ok=True)

    # persist the idea where video_agent reads it
    if idea.strip():
        (INPUT_DIR / "idea.txt").write_text(idea.strip())
    else:
        (INPUT_DIR / "idea.txt").unlink(missing_ok=True)  # no stale ideas

    log = st.empty()
    lines = []
    env = {**os.environ, "GROQ_API_KEY": api_key}
    proc = subprocess.Popen(
        [sys.executable, "video_agent.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    for raw in proc.stdout:
        clean = raw.replace("\r", "\n").rstrip()
        if (not clean or clean.startswith(("chunk:", "frame=", "frame_index"))
                or "it/s" in clean or "size=" in clean):
            continue
        lines.append(clean)
        log.code("\n".join(lines[-10:]), language=None)

    proc.wait()
    out_path = OUTPUT_DIR / "output.mp4"

    if proc.returncode == 0 and out_path.exists():
        log.success("Render complete!")
        plan_file = OUTPUT_DIR / "plan.json"
        if plan_file.exists():
            with st.expander("📋 The agent's edit plan", expanded=False):
                st.json(json.loads(plan_file.read_text()))
        st.video(str(out_path))
        with open(out_path, "rb") as f:
            st.download_button("⬇ Download output.mp4", f.read(),
                               file_name="output.mp4",
                               mime="video/mp4")
    else:
        st.error(f"Agent failed (exit {proc.returncode}). See log above. "
                 "Is GROQ_API_KEY set in the environment where streamlit runs?")
