# AI Video Editor Agent

A short film editing agent built from scratch. The core idea: an LLM acts as
the creative director, real computer vision models handle perception, and ffmpeg
renders at native speed. No timeline GUI, no manual keyframes — you give it raw
footage and a rough idea, it gives you a cut.

This started as a learning project to understand AI agents (how an LLM + tools
+ a loop actually work), and grew into something aimed at real short film editing.

---

## What is actually built (current state)

```
input/  (your videos, images, optional music, optional idea.txt)
  │
  ├── scan_media()          ffprobe per file → duration, resolution,
  │   video_agent.py        name_meaning (stem with _ → spaces)
  │
  ├── perceive()            per video:
  │   perception.py           ffmpeg scdet   → scene cut timestamps
  │                           ffmpeg silence → dead-air ranges
  │                           extract_frames → 1 jpg/sec (max 14)
  │                           vision LLM     → per-frame: desc, energy 0-10,
  │                           (qwen3.6-27b)    dead_air flag (batched, 8/req)
  │                         per image:
  │                           vision LLM     → one-line description
  │                         → saves output/content.json
  │
  ├── ask_brain()           Groq LLM (gpt-oss-120b) receives:
  │   video_agent.py          • media inventory (file, duration, resolution,
  │                             name_meaning)
  │                           • content analysis (frame descriptions, energy,
  │                             dead_air, silence ranges, scene cuts)
  │                           • user's rough idea (or creative freedom)
  │                         → outputs JSON edit plan
  │
  ├── validate_plan()       clamps trims within actual duration,
  │   video_agent.py        drops hallucinated filenames, fixes bad
  │                         transitions, warns about unused media
  │                         → saves output/plan.json
  │
  └── render()              single ffmpeg filter_complex command:
      ffmpeg_render.py        • scale + center-crop (matching aspect)
                              • blur-pad (mismatched aspect — no decapitation)
                              • xfade transitions (cut/fade/crossfade/dip)
                              • zoompan Ken Burns on images (frame-exact,
                                no freeze bug)
                              • drawtext captions
                              • speed ramp (setpts)
                              • black & white (hue=s=0)
                              • audio: atrim per clip, adelay to timeline
                                position, amix, alimiter, hard -t cap
                              → output/output.mp4
```

**Web UI** (`app.py` — Streamlit):
- Upload media (session-state tracked — rename doesn't re-create originals)
- Rename files in browser (names = agent's content signal)
- Remove individual files or clear all
- Type rough idea or leave blank for agent's creative freedom
- Watch scan/plan/render log live
- Play result inline, download mp4
- View the agent's edit plan as JSON

---

## Project files

| File | Role |
|---|---|
| `agent.py` | Original chat agent — Groq LLM + calculator + web search tool loop. Shows the core agent pattern. |
| `video_agent.py` | Main pipeline: scan → perceive → plan → validate → render |
| `perception.py` | The agent's eyes: frame extraction, silence detection, scene detection, vision LLM descriptions |
| `ffmpeg_render.py` | Codegen executor: JSON plan → one ffmpeg filter_complex; aspect-safe; zoompan; audio mixing |
| `app.py` | Streamlit web UI |

---

## How to run

```bash
source .venv/bin/activate
export GROQ_API_KEY="gsk_..."   # console.groq.com/keys — free tier works

# CLI
python video_agent.py "punchy short film, start wide, end on close-up"

# Web UI
streamlit run app.py
# → http://localhost:8501
```

Outputs:
- `output/output.mp4` — the rendered video
- `output/plan.json` — the LLM's edit plan (which clips, trims, transitions)
- `output/content.json` — raw perception data (frame descriptions, silence, cuts)

**Naming tip:** filenames are the agent's primary content signal for footage
the vision model hasn't analysed. `VID_0032.mp4` → useless.
`archery_aim_close_up.mp4` → shot type, subject, action, all readable.

---

## Why the current architecture still falls short

**1. The LLM still guesses timestamps**
Even with frame descriptions and scene-cut times, the planner receives prose
and outputs arbitrary `[start, end]` floats. LLMs are bad at continuous
temporal arithmetic. A clip described as "high energy at 3s" might get trimmed
to `start: 2.1, end: 4.8` correctly — or to `start: 0.0, end: 6.0` with the
good moment buried in dead air. There is no enforcement.

**2. Perception is still frame-by-frame, not motion-aware**
1 frame/sec misses action boundaries (when a movement starts or finishes) and
gives no signal about camera motion (static vs. pan vs. handheld shake). The
vision model receives a frozen image and infers motion from context.

**3. Single-pass planning with no critique**
The edit plan is generated once and rendered. If the first cut is awkward, the
agent never finds out. There is no feedback loop.

---

## The redesigned architecture (v2 — in progress)

**Candidate Atoms → Story Graph → Critic Loop**

Deterministically slice footage into discrete "usable takes" first, enrich
each atom with cinematic metadata, then make the LLM act as a sequence
assembler and critic.

```
RAW FOOTAGE + MUSIC / DIALOGUE TRACK
       │
       ├── 1. ATOMIZER  (deterministic CV + audio)
       │      ├─ TransNetV2            → hard & soft shot boundaries (ms precision)
       │      ├─ faster-whisper        → word-level timestamps, dialogue lines
       │      ├─ librosa               → beat grid, downbeats, RMS energy curve
       │      └─ optical flow          → motion peaks, static hold windows
       │      ⇒  discrete Clip Atoms   e.g. A04: 00:12.4–00:15.8
       │
       ├── 2. CINEMA ENRICHER  (per-atom tagging)
       │      ├─ CinemaCLIP / shot_scale  → shot scale (ECU/CU/MCU/MS/WS),
       │      │                              angle, lighting, motion type
       │      ├─ Vision LLM              → 3-frame strip (start|mid|end)
       │      │   (start|mid|end)          → action_delta, visual_anchor,
       │      │                              camera_motion
       │      └─ Audio tag               → speech | ambient | music_peak | silence
       │
       ├── 3. MULTI-STAGE PLANNER  (agentic loop, not one-shot)
       │      ├─ Director prompt   → narrative beat sheet, atom IDs per beat
       │      ├─ Editor prompt     → enforce shot grammar (WS→MS→CU,
       │      │                      no same-angle jump cuts, pacing curve)
       │      ├─ Beat/word snap    → deterministic code snaps cuts to nearest
       │      │                      downbeat, word pause, or motion peak
       │      └─ Proxy critic      → render 360p proxy (~2s in ffmpeg)
       │                             → filmstrip of cut-point pairs
       │                             → Vision LLM flags jump cuts / dead air
       │                             → 1–2 automated revision passes
       │
       └── 4. DETERMINISTIC RENDERER  (same as now, unchanged)
              └─ single-pass ffmpeg filter_complex
                 full res + J/L-cut audio offsets + loudness norm
```

The LLM's job drops from continuous temporal regression (where it fails)
to discrete sequence selection (`["A04", "A12", "A02", ...]`) — which is
what sequence models do well. CinemaCLIP gives the planner real film-language
data (shot scale, angle, mood) instead of prose descriptions.

---

## Open research questions

**Can a model learn *when* to cut from watching real films?**
FilmGPT (arxiv 2607.14645, June 2025) attempts this — an autoregressive model
trained on 1100 feature films that predicts the next shot from previous context.
It naturally learns idioms like establishing→medium→close-up and cutting on
action. The question is whether film editing is learnable from pattern statistics
alone, or whether it requires semantic understanding of narrative intent.

**What does "pacing" mean as a learnable signal?**
Average shot length (ASL) varies widely across genres and eras. Within a single
short film it's dynamic — faster into action, slower on emotion, held on reveals.
No existing model formalizes this as a time-series prediction problem. A
regression head on ASL-per-beat curves from annotated films could give the
planner a pacing budget.

**How do you evaluate an edit automatically?**
Currently there's no way to measure whether the output is good without watching
it. Proxy metrics: cut frequency vs. audio energy correlation, shot-scale
variety score, dialogue integrity (did any cut clip a spoken word?). None of
these fully correlate with human judgment. An automated edit quality metric is
an open problem.

**When should a trained model replace the LLM?**
Atom selection over a known discrete catalog might be better served by a small
trained model than a large general LLM. Narrative framing (beat sheet, emotional
arc) is where LLM reasoning genuinely helps. The boundary is unclear and
probably task-dependent.

---

## Related work

| | |
|---|---|
| **TransNetV2** | `github.com/soCzech/TransNetV2` — shot boundary detection, pretrained on 1M+ transitions |
| **CinemaCLIP** | `github.com/Synopsis/cinemaclip` — 23-head cinema classifier (scale, angle, lighting, motion) |
| **shot_scale** | `huggingface.co/aslakey/shot_scale` — DinoV2 fine-tuned on 5000 annotated cinema frames |
| **what-a-shot** | `huggingface.co/szymonrucinski/what-a-shot` — ONNX, runs on CPU, no PyTorch |
| **FilmGPT** | `arxiv.org/abs/2607.14645` — autoregressive film editing model |
| **MovieNet** | `movienet.github.io` — 1100-film dataset with shot/scene annotations |
| **faster-whisper** | `github.com/SYSTRAN/faster-whisper` — word-level speech timestamps, local |
| **librosa** | `librosa.org` — beat tracking, energy curves, onset detection |

---

## Dependencies

```
groq          LLM API (planning brain + vision)
ddgs          web search (chat agent only)
requests      HTTP client
streamlit     web UI
ffmpeg        system install — rendering, probing, frame extraction
```

No MoviePy. All compositing runs inside ffmpeg's C code.
