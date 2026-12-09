"""
AI Video Editor — two modes:

  Auto Edit   : upload → agent plans + renders → download mp4
  Assisted    : upload → agent proposes plan → you review/tweak → render
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="AI Video Editor", page_icon="🎬", layout="wide")

REPO_ROOT   = Path(__file__).parent.resolve()
_on_cloud   = not os.access(str(REPO_ROOT), os.W_OK)
_base       = Path("/tmp/vidagent") if _on_cloud else REPO_ROOT
INPUT_DIR   = _base / "input"
OUTPUT_DIR  = _base / "output"
INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MEDIA_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi",
             ".jpg", ".jpeg", ".png", ".webp", ".bmp",
             ".mp3", ".wav", ".m4a", ".ogg", ".flac"}

def _get_api_key() -> str:
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return ""

GROQ_API_KEY = _get_api_key()

# ------------------------------------------------------------------ header --

st.title("🎬 AI Video Editor")

# ----------------------------------------------------------------- sidebar --

with st.sidebar:
    st.header("Settings")

    if GROQ_API_KEY:
        st.success("Groq API key loaded ✓")
    else:
        st.error("No GROQ_API_KEY found")
        st.markdown("Streamlit Cloud: **Settings → Secrets**\n"
                    "```toml\nGROQ_API_KEY = \"gsk_...\"\n```")

    st.divider()
    mode = st.radio("Edit mode", ["🤖 Auto Edit", "✏️ Assisted Edit"],
                    help="Auto: agent plans + renders in one shot.\n"
                         "Assisted: agent proposes a plan, you tweak it, then render.")

    st.divider()
    if OUTPUT_DIR.joinpath("output.mp4").exists():
        if st.button("🗑 Clear output"):
            OUTPUT_DIR.joinpath("output.mp4").unlink(missing_ok=True)
            st.session_state.pop("plan", None)
            st.rerun()

# ------------------------------------------------------------------ upload --

st.subheader("1. Upload media")
uploaded = st.file_uploader(
    "Videos, images, music",
    type=["mp4","mov","mkv","webm","avi","jpg","jpeg","png","webp","mp3","wav","m4a"],
    accept_multiple_files=True,
    label_visibility="collapsed",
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
    st.success(", ".join(f.name for f in uploaded) + " uploaded")

# ------------------------------------------------------------ manage files --

media_files = sorted([p for p in INPUT_DIR.iterdir()
                      if p.suffix.lower() in MEDIA_EXT]) if INPUT_DIR.exists() else []

if media_files:
    with st.expander(f"🗂 Manage files ({len(media_files)} in input/)"):
        st.caption("Rename files so the agent knows what each clip shows. "
                   "`VID_001.mp4` → `archery_practice.mp4`")
        new_names = {}
        for p in media_files:
            c1, c2, c3 = st.columns([1.2, 2, 0.25])
            c1.code(p.name, language=None)
            new_names[p] = c2.text_input("", value=p.stem, key=f"rn_{p.name}",
                                          label_visibility="collapsed")
            if c3.button("✕", key=f"del_{p.name}"):
                p.unlink()
                st.rerun()
        col_r, col_c = st.columns([1, 1])
        if col_r.button("Apply renames"):
            applied, used = [], set()
            for old, stem in new_names.items():
                stem = (stem or old.stem).strip().replace(" ", "_")
                if not stem or stem == old.stem:
                    continue
                tgt = INPUT_DIR / f"{stem}{old.suffix.lower()}"
                i = 1
                while tgt.exists() or tgt.stem in used:
                    i += 1; tgt = INPUT_DIR / f"{stem}_{i}{old.suffix.lower()}"
                old.rename(tgt); used.add(tgt.stem)
                applied.append(f"{old.name} → {tgt.name}")
            if applied:
                st.success("\n".join(f"• {a}" for a in applied))
                st.rerun()
        if col_c.button("🗑 Remove all"):
            for p in media_files:
                p.unlink()
            st.session_state.pop("saved_files", None)
            st.rerun()
else:
    st.info("No media yet — upload clips above.")

# --------------------------------------------------------------------- idea --

st.subheader("2. Describe the edit")
idea = st.text_area("", placeholder=(
    '"trailer" / "full assembly" / "slow and cinematic" / '
    '"punchy cuts synced to beat" — or leave blank'
), label_visibility="collapsed")

has_media = bool(media_files)

# ================================================================= AUTO MODE ==

if mode == "🤖 Auto Edit":
    st.subheader("3. Run")
    if st.button("🎬 Auto Edit", type="primary",
                 disabled=not GROQ_API_KEY or not has_media):
        if idea.strip():
            (INPUT_DIR / "idea.txt").write_text(idea.strip())
        else:
            (INPUT_DIR / "idea.txt").unlink(missing_ok=True)

        log = st.empty()
        lines = []
        env = {**os.environ, "GROQ_API_KEY": GROQ_API_KEY,
               "VIDAGENT_INPUT_DIR": str(INPUT_DIR),
               "VIDAGENT_OUTPUT_DIR": str(OUTPUT_DIR)}
        proc = subprocess.Popen(
            [sys.executable, str(REPO_ROOT / "video_agent.py")],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, cwd=str(REPO_ROOT), env=env)
        for raw in proc.stdout:
            clean = raw.replace("\r", "\n").rstrip()
            if (not clean or any(clean.startswith(x) for x in
                    ("chunk:", "frame=", "frame_index")) or
                    "it/s" in clean or "size=" in clean):
                continue
            lines.append(clean)
            log.code("\n".join(lines[-10:]), language=None)
        proc.wait()

        out_path = OUTPUT_DIR / "output.mp4"
        if proc.returncode == 0 and out_path.exists():
            log.success("Done!")
            if (OUTPUT_DIR / "plan.json").exists():
                with st.expander("📋 Edit plan"):
                    st.json(json.loads((OUTPUT_DIR / "plan.json").read_text()))
            st.video(str(out_path))
            st.download_button("⬇ Download", out_path.read_bytes(),
                               "output.mp4", "video/mp4")
        else:
            st.error(f"Failed (exit {proc.returncode}). Check the log above.")

# ============================================================= ASSISTED MODE ==

else:
    st.subheader("3. Generate plan")

    # ---- step A: generate or show existing plan ----
    gen_col, reset_col = st.columns([1, 1])
    if gen_col.button("💡 Generate edit plan", type="primary",
                      disabled=not GROQ_API_KEY or not has_media):
        with st.spinner("Agent is planning the edit..."):
            env = {**os.environ, "GROQ_API_KEY": GROQ_API_KEY,
                   "VIDAGENT_INPUT_DIR": str(INPUT_DIR),
                   "VIDAGENT_OUTPUT_DIR": str(OUTPUT_DIR)}
            if idea.strip():
                (INPUT_DIR / "idea.txt").write_text(idea.strip())
            else:
                (INPUT_DIR / "idea.txt").unlink(missing_ok=True)
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "video_agent.py"), "--plan-only"],
                capture_output=True, text=True, cwd=str(REPO_ROOT), env=env)
        if result.returncode == 0 and (OUTPUT_DIR / "plan.json").exists():
            st.session_state.plan = json.loads(
                (OUTPUT_DIR / "plan.json").read_text())
            st.rerun()
        else:
            st.error("Planning failed:\n" + result.stdout[-2000:] +
                     result.stderr[-500:])

    if reset_col.button("🗑 Clear plan"):
        st.session_state.pop("plan", None)
        st.rerun()

    # ---- step B: show and edit the plan ----
    if "plan" in st.session_state:
        plan = st.session_state.plan
        seq  = plan.get("sequence", [])

        st.subheader("4. Review & tweak")
        st.caption("Change any field. Drag rows to reorder is not yet supported — "
                   "use the ↑↓ buttons or just re-generate after giving clearer instructions.")

        TRANSITIONS = ["cut", "fade", "crossfade", "dip"]
        updated_seq = []

        for i, item in enumerate(seq):
            with st.expander(
                f"Clip {i+1}: {item['source']}  |  "
                f"{item.get('start','')!s}s–{item.get('end','')!s}s  |  "
                f"{item.get('transition','cut')}",
                expanded=False
            ):
                c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
                is_video = Path(item["source"]).suffix.lower() in \
                           {".mp4",".mov",".mkv",".webm",".avi"}

                # source (read-only label)
                c1.markdown(f"**{item['source']}**")

                if is_video:
                    start = c2.number_input("Start (s)", value=float(item.get("start") or 0),
                                            min_value=0.0, step=0.1, key=f"s_{i}")
                    end   = c3.number_input("End (s)",   value=float(item.get("end") or 0),
                                            min_value=0.0, step=0.1, key=f"e_{i}")
                else:
                    dur   = c2.number_input("Duration (s)", value=float(item.get("duration") or 3),
                                            min_value=0.5, step=0.5, key=f"d_{i}")
                    zoom  = c3.checkbox("Ken Burns zoom", value=bool(item.get("zoom")),
                                        key=f"z_{i}")

                tr  = c4.selectbox("Transition out", TRANSITIONS,
                                   index=TRANSITIONS.index(item.get("transition","cut")),
                                   key=f"tr_{i}")
                cap = st.text_input("Caption (leave blank for none)",
                                    value=item.get("caption",""), key=f"cap_{i}")

                row_col1, row_col2, row_col3 = st.columns([1, 1, 2])
                move_up   = row_col1.button("↑ Move up",   key=f"up_{i}",   disabled=i==0)
                move_down = row_col2.button("↓ Move down", key=f"dn_{i}",   disabled=i==len(seq)-1)
                remove    = row_col3.button("🗑 Remove this clip", key=f"rm_{i}")

                entry = dict(item)
                if is_video:
                    entry["start"] = start
                    entry["end"]   = end
                else:
                    entry["duration"] = dur
                    entry["zoom"]     = zoom
                entry["transition"] = tr
                if cap.strip():
                    entry["caption"] = cap.strip()
                else:
                    entry.pop("caption", None)

                if remove:
                    continue   # skip adding to updated_seq
                if move_up:
                    seq[i-1], seq[i] = seq[i], seq[i-1]
                    st.session_state.plan["sequence"] = seq
                    st.rerun()
                if move_down:
                    seq[i+1], seq[i] = seq[i], seq[i+1]
                    st.session_state.plan["sequence"] = seq
                    st.rerun()

                updated_seq.append(entry)

        st.session_state.plan["sequence"] = updated_seq

        # natural language tweak
        st.subheader("Or describe a change")
        tweak = st.text_input("", placeholder=(
            '"swap clip 2 and clip 4" / "make all transitions crossfade" / '
            '"cut clip 3 to first 2 seconds"'),
            label_visibility="collapsed")
        if st.button("Apply suggestion") and tweak.strip():
            with st.spinner("Applying..."):
                env = {**os.environ, "GROQ_API_KEY": GROQ_API_KEY,
                       "VIDAGENT_INPUT_DIR": str(INPUT_DIR),
                       "VIDAGENT_OUTPUT_DIR": str(OUTPUT_DIR)}
                current_plan = json.dumps(st.session_state.plan)
                result = subprocess.run(
                    [sys.executable, str(REPO_ROOT / "video_agent.py"),
                     "--tweak", tweak, "--current-plan", current_plan],
                    capture_output=True, text=True, cwd=str(REPO_ROOT), env=env)
            if result.returncode == 0 and (OUTPUT_DIR / "plan.json").exists():
                st.session_state.plan = json.loads(
                    (OUTPUT_DIR / "plan.json").read_text())
                st.rerun()
            else:
                st.error("Tweak failed: " + result.stdout[-1000:])

        # ---- step C: render ----
        st.subheader("5. Render")
        if st.button("🎬 Render this plan", type="primary"):
            (OUTPUT_DIR / "plan.json").write_text(
                json.dumps(st.session_state.plan, indent=1))
            log = st.empty()
            lines = []
            env = {**os.environ, "GROQ_API_KEY": GROQ_API_KEY,
                   "VIDAGENT_INPUT_DIR": str(INPUT_DIR),
                   "VIDAGENT_OUTPUT_DIR": str(OUTPUT_DIR)}
            proc = subprocess.Popen(
                [sys.executable, str(REPO_ROOT / "video_agent.py"), "--render-only"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, cwd=str(REPO_ROOT), env=env)
            for raw in proc.stdout:
                clean = raw.replace("\r", "\n").rstrip()
                if (not clean or any(clean.startswith(x) for x in
                        ("chunk:", "frame=")) or "it/s" in clean):
                    continue
                lines.append(clean)
                log.code("\n".join(lines[-8:]), language=None)
            proc.wait()

            out_path = OUTPUT_DIR / "output.mp4"
            if proc.returncode == 0 and out_path.exists():
                log.success("Render complete!")
                st.video(str(out_path))
                st.download_button("⬇ Download", out_path.read_bytes(),
                                   "output.mp4", "video/mp4")
            else:
                st.error("Render failed. Check log above.")
