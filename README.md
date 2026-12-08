# Mini AI Agents

Two learning projects showing the core agent pattern: **LLM decides, code executes.**

## 1. `agent.py` — chat agent with tools

An LLM (Groq) with `calculator` and `web_search` tools, in a classic tool-call loop.

```bash
source .venv/bin/activate
export GROQ_API_KEY="gsk_..."   # console.groq.com/keys
python agent.py
```

## 2. `video_agent.py` — LLM-planned video editor

Drop media into `input/` (mp4/mov/mkv/webm/avi, jpg/png/webp, optional mp3/wav
for background music, optional `idea.txt` for your rough idea), then:

```bash
python video_agent.py "make a moody cinematic montage"   # idea as argument too
```

The LLM (Groq, or local Ollama if no API key) inventories the files and emits
an edit plan: order, trims, transitions, captions, speed, zoom, music volume.
Python renders it with MoviePy to `output/output.mp4`.

### Design: planner/executor, not tool-loop

The LLM never touches pixels — it only outputs a JSON plan. A validator fixes
or drops bad entries, then the executor renders deterministically. Same source
file can appear many times with different trims, so the LLM can intercut
(video1-cut, video2-cut, back to video1...) like a real editor.

### Plan fields (what the LLM controls)

| field | effect |
|---|---|
| `title` | opening title card |
| `orientation` | landscape or portrait |
| `source`/`start`/`end` | file + trim window for videos |
| `duration` | display time for images |
| `transition` | cut / fade / crossfade / dip-to-black |
| `zoom` | slow Ken Burns push-in |
| `speed` | 0.5 = half-speed slow-mo |
| `bw` | black & white |
| `volume` | that clip's audio level |
| `music_volume` | background music level |

### Environment variables

- `GROQ_API_KEY` — brain (primary)
- `AGENT_MODEL` — Groq model (default `openai/gpt-oss-120b`)
- `VID_AGENT_MODEL` — Ollama model if used as fallback (`llama3.2:3b`)
- `OLLAMA_URL` — local Ollama (default `http://localhost:11434`)

### Requirements

`pip install -r requirements.txt` (groq, ddgs, moviepy, requests) and a
system `ffmpeg`.

## 3. `app.py` — web UI for the video editor

```bash
source .venv/bin/activate
export GROQ_API_KEY="gsk_..."
streamlit run app.py
```

Then open http://localhost:8501 in your browser: upload clips/images/music,
type your rough idea (or leave blank for agent's choice), press "Edit it",
watch the agent's plan and render log live, then play or download
`output.mp4` right in the page.
