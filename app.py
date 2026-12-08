"""
Web UI for the Video Editing Agent.

Run with:
    streamlit run app.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="AI Video Editor", page_icon="🎬", layout="centered")

# Repo root = directory this file lives in. All relative paths resolve here.
REPO_ROOT = Path(__file__).parent.resolve()

# Use /tmp on Streamlit Cloud (repo is read-only); fall back to repo-local dirs
# locally (nicer for development).
_on_cloud = not os.access(str(REPO_ROOT), os.W_OK)
_base = Path("/tmp/vidagent") if _on_cloud else REPO_ROOT
INPUT_DIR  = _base / "input"
OUTPUT_DIR = _base / "output"
INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---- resolve API key: env var > st.secrets > nothing ----
def _get_api_key() -> str:
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return ""

GROQ_API_KEY = _get_api_key()

# ------------------------------------------------------------------ page --

st.title("🎬 AI Video Editor")
st.caption(
    "Drop your clips and images, describe the vibe, and the agent plans and "
    "renders the final cut. "
    "💡 Name files descriptively — `archery_aim.mp4` not `VID_001.mp4`."
)

# ---------------------------------------------------------------- sidebar --

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Upload** videos / images (and an mp3 for background music)\n"
        "2. **Rename** files so the agent understands content\n"
        "3. **Describe** the edit — or leave blank for creative freedom\n"
        "4. The LLM writes an edit plan; ffmpeg renders it\n"
    )

    st.divider()
    if GROQ_API_KEY:
        st.success("Groq API key loaded ✓")
    else:
        st.error("No GROQ_API_KEY found")
        st.markdown(
            "On Streamlit Cloud: **Settings → Secrets**\n"
            "```toml\nGROQ_API_KEY = \"gsk_...\"\n```\n"
            "Locally: set in `.streamlit/secrets.toml`"
        )

    st.divider()
    if OUTPUT_DIR.joinpath("output.mp4").exists():
        if st.button("🗑 Clear current output"):
            OUTPUT_DIR.joinpath("output.mp4").unlink(missing_ok=True)
            st.rerun()

# ------------------------------------------------------------------ upload --

MEDIA_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi",
             ".jpg", ".jpeg", ".png", ".webp", ".bmp",
             ".mp3", ".wav", ".m4a", ".ogg", ".flac"}

uploaded = st.file_uploader(
    "Upload media (video, images, music)",
    type=["mp4", "mov", "mkv", "webm", "avi",
          "jpg", "jpeg", "png", "webp",
          "mp3", "wav", "m4a"],
    accept_multiple_files=True,
)

if uploaded:
    if "saved_files" not in st.session_state:
        st.session_state.saved_files = {}
    for f in uploaded:
        sig = (f.name, f.size)
        if sig in st.session_state.saved_files:
            continue
        dest = INPUT_DIR / f.name
        if not dest.exists():
            dest.write_bytes(f.getbuffer())
        st.session_state.saved_files[sig] = True
    st.success(f"{len(uploaded)} file(s) uploaded — " +
               ", ".join(f.name for f in uploaded))
else:
    media_in = [p for p in sorted(INPUT_DIR.iterdir())
                if p.suffix.lower() in MEDIA_EXT] if INPUT_DIR.exists() else []
    if media_in:
        st.info("Files in input/: " + ", ".join(p.name for p in media_in))
    else:
        st.info("No media yet — upload some clips to begin.")

# ----------------------------------------------------------- manage panel --

media_files = ([p for p in sorted(INPUT_DIR.iterdir())
                if p.suffix.lower() in MEDIA_EXT]
               if INPUT_DIR.exists() else [])

if media_files:
    with st.expander(
        "🗂 Manage files — rename so the agent knows content, remove what you don't want",
        expanded=len(media_files) < 8
    ):
        st.caption(
            "The LLM never sees your video — the filename is what it plans from. "
            "`VID_001.mp4` → `archery_aim.mp4`"
        )
        new_names = {}
        for p in media_files:
            col1, col2, col3 = st.columns([1, 2, 0.3])
            col1.code(p.name)
            new_names[p] = col2.text_input(
                "new name", value=p.stem, key=f"rename_{p.name}",
                label_visibility="collapsed",
                placeholder="descriptive_name_no_spaces")
            if col3.button("✕", key=f"del_{p.name}", help=f"Remove {p.name}"):
                p.unlink()
                st.rerun()

        if st.button("Apply renames"):
            used, applied = set(), []
            for old, new_stem in new_names.items():
                new_stem = (new_stem or old.stem).strip().replace(" ", "_")
                if not new_stem or new_stem == old.stem:
                    continue
                target = INPUT_DIR / f"{new_stem}{old.suffix.lower()}"
                i = 1
                while target.exists() or target.stem in used:
                    i += 1
                    target = INPUT_DIR / f"{new_stem}_{i}{old.suffix.lower()}"
                old.rename(target)
                used.add(target.stem)
                applied.append(f"{old.name} → {target.name}")
            if applied:
                st.success("Renamed:\n" + "\n".join(f"• {a}" for a in applied))
                st.rerun()
            else:
                st.info("Nothing to rename.")

        _, _, col_all = st.columns([1, 1, 1])
        if col_all.button("🗑 Remove ALL media"):
            for p in media_files:
                p.unlink()
            st.session_state.pop("saved_files", None)
            st.rerun()

# -------------------------------------------------------------------- run --

idea = st.text_area(
    "Your rough idea / instructions (optional)",
    placeholder='"punchy trailer, fast cuts, end on the wide shot"',
)

has_media = bool(media_files or uploaded)
if st.button("🎬 Edit it", type="primary",
             disabled=not GROQ_API_KEY or not has_media):

    if not GROQ_API_KEY:
        st.error("Set GROQ_API_KEY in Streamlit Secrets first.")
        st.stop()

    if idea.strip():
        (INPUT_DIR / "idea.txt").write_text(idea.strip())
    else:
        (INPUT_DIR / "idea.txt").unlink(missing_ok=True)

    log = st.empty()
    lines = []
    env = {
        **os.environ,
        "GROQ_API_KEY": GROQ_API_KEY,
        # tell video_agent.py where input/output live
        "VIDAGENT_INPUT_DIR":  str(INPUT_DIR),
        "VIDAGENT_OUTPUT_DIR": str(OUTPUT_DIR),
    }
    proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "video_agent.py")],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        cwd=str(REPO_ROOT),
        env=env,
    )
    for raw in proc.stdout:
        clean = raw.replace("\r", "\n").rstrip()
        if (not clean
                or clean.startswith(("chunk:", "frame=", "frame_index"))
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
            with st.expander("📋 Agent's edit plan", expanded=False):
                st.json(json.loads(plan_file.read_text()))
        st.video(str(out_path))
        with open(out_path, "rb") as fh:
            st.download_button(
                "⬇ Download output.mp4", fh.read(),
                file_name="output.mp4", mime="video/mp4")
    else:
        st.error(
            f"Agent failed (exit {proc.returncode}). "
            "Check the log above. Is GROQ_API_KEY set in Streamlit Secrets?")
