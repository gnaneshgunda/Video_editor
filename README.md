# AI Video Editor Agent

A short film editing agent built from scratch. The core idea: an LLM acts as
the creative director, real computer vision models handle perception, and ffmpeg
renders at native speed. No timeline GUI, no manual keyframes — you give it raw
footage and a rough idea, it gives you a cut.

This started as a learning project to understand AI agents (how an LLM + tools
+ a loop actually work), and grew into something aimed at real short film editing.

---

## Current Architecture (v1)

```
input/
  │
  ├─ ffprobe            → duration, resolution per file
  ├─ ffmpeg scdet       → pixel-diff scene timestamps
  ├─ ffmpeg silence     → silent ranges
  └─ vision LLM         → 1 frame/sec descriptions, energy scores
  │
  ▼
LLM planner             → one-shot JSON plan (source, start, end, transition...)
  │
  ▼
validator               → clamp trims, drop hallucinated filenames
  │
  ▼
ffmpeg filter_complex   → renders at native speed
  │
  ▼
output.mp4
```

**Files:**
- `agent.py` — the original chat agent (Groq LLM + calculator + web search),
  shows the core tool-call loop pattern
- `video_agent.py` — scan → perceive → plan → validate → render
- `perception.py` — frame extraction, silence detection, scene detection,
  vision LLM descriptions
- `ffmpeg_render.py` — JSON plan → single ffmpeg filter_complex; blur-pad
  aspect correction; xfade transitions; zoompan; audio mixing
- `app.py` — Streamlit UI: upload, rename, describe idea, watch render, download

---

## Why the Current Architecture Fails

**1. Pre-segmentation happens too late (or not at all)**
We feed whole raw files and scdet timestamps to the LLM and ask it to invent
arbitrary `[start, end]` floats. LLMs are terrible at continuous temporal math.
The model hallucinates timestamps, picks arbitrary thirds of clips, and has no
real signal about where natural cuts exist.

**2. Perception is decoupled from motion and audio**
Sampling one static frame per second misses action boundaries (when a movement
starts or finishes) and dialogue/beat boundaries (where a sentence ends, where
a musical bar lands). The LLM receives a prose description of a frozen frame
and is expected to infer pacing from that.

**3. Single-pass planning with no critique**
Editing is iterative. Generating the entire plan in one shot guarantees
compounding pacing errors — a bad early trim shifts every downstream timing
decision. There is no mechanism to inspect the cut, flag dead air between
shots, or catch jump cuts before the full render.

---

## The Redesigned Architecture (v2 — in progress)

**Candidate Atoms → Story Graph → Critic Loop**

Instead of asking the LLM to slice raw footage, deterministically slice the
footage into atomic "usable takes" first, enrich each atom with cinematic
metadata, then make the LLM act as a sequence assembler and critic.

```
RAW FOOTAGE + MUSIC / DIALOGUE TRACK
       │
       ├── 1. ATOMIZER  (deterministic CV + audio)
       │      ├─ TransNetV2 / PySceneDetect   → hard & soft shot boundaries
       │      ├─ faster-whisper               → word-level timestamps, dialogue lines
       │      ├─ librosa / madmom             → beat grid, downbeats, RMS energy curve
       │      └─ optical flow / frame diff    → motion peaks, static hold windows
       │      ⇒  discrete Clip Atoms  e.g. A04: 00:12.4–00:15.8
       │
       ├── 2. CINEMA ENRICHER  (per-atom tagging)
       │      ├─ CinemaCLIP / shot_scale      → shot scale (ECU/CU/MCU/MS/WS),
       │      │                                  angle, lighting, motion type
       │      ├─ Vision LLM (3-frame strip)   → start|mid|end contact sheet
       │      │                                  → action arc, visual anchor,
       │      │                                    camera motion
       │      └─ Audio tag                    → speech | ambient | music_peak | silence
       │
       ├── 3. MULTI-STAGE PLANNER  (agentic loop, not one-shot)
       │      ├─ Stage A  Director prompt    → 4–6 beat narrative outline,
       │      │                                 candidate Atom IDs per beat
       │      ├─ Stage B  Editor prompt      → enforce shot grammar
       │      │                                 (WS→MS→CU progression,
       │      │                                  no same-angle jump cuts,
       │      │                                  pacing curve: shorter ASL
       │      │                                  on high-energy beats)
       │      ├─ Stage C  Beat/word snap     → deterministic code snaps every
       │      │                                 cut to nearest downbeat, word
       │      │                                 pause, or motion peak
       │      └─ Stage D  Proxy critic       → render 360p proxy (~2s in ffmpeg)
       │                                       → filmstrip of cut-point pairs
       │                                       → Vision LLM flags jump cuts,
       │                                         dead air, pacing mismatches
       │                                       → 1–2 automated revision passes
       │
       └── 4. DETERMINISTIC RENDERER
              └─ single-pass ffmpeg filter_complex
                 full resolution + J/L-cut audio offsets + loudness norm
```

---

## Upgrade Roadmap (ordered by ROI)

### 1. Clip Atoms — stop asking the LLM for timestamps

Never ask the LLM to invent `start_time` and `end_time` from scratch.

- Run **TransNetV2** to split at real camera cuts (pretrained weights:
  `github.com/soCzech/TransNetV2`)
- Further split long continuous takes (>6s) at motion valleys (OpenCV
  frame-diff / optical flow magnitude) or speech pauses (faster-whisper
  word timestamps)
- Give the LLM a discrete catalog of Clip Atoms (`A01, A02, ...`) with
  pre-validated boundaries, duration, and a 1-line action arc

The LLM's job drops from continuous temporal regression (where it fails)
to discrete sequence selection (`["A04", "A12", "A02", ...]`) — which is
exactly what sequence models are good at.

**New file:** `atomizer.py` — outputs `output/atoms.json`

### 2. 3-Frame horizontal contact sheets

Single-frame descriptions lose temporal direction. You can't tell if someone
is sitting down or standing up from one frame.

For each Clip Atom stitch its first, middle, and last frame side-by-side:

```
[ Start frame | Mid frame | End frame ]
```

Send that single image to the vision LLM and ask for structured JSON:
```json
{
  "shot_scale": "MCU",
  "camera_motion": "static",
  "action_delta": "subject turns head toward door and smiles",
  "visual_anchor": "center"
}
```

`action_delta` (what changes from frame 1 to frame 3) is the key field —
it tells the planner whether a clip has internal movement or is a static hold.
`visual_anchor` prevents jarring jump cuts when two consecutive clips have
subjects on opposite sides of frame.

Alternatively, run **CinemaCLIP** (`pip install cinemaclip`) locally for
shot scale, angle, lighting, and motion type with zero API cost — 23
classifier heads, fine-tuned on real cinema by domain experts.

### 3. Beat-snapping and audio-first cutting

Human edits feel cohesive because cuts land on sound, not on visual convenience.

**Music montage:**
- Run `librosa.beat.beat_track` on the background track to extract downbeats
- Let the LLM pick a duration bucket (short ~1.5s, medium ~3s, hold ~5s)
- Python snaps the exact trim to the nearest musical bar before generating
  the ffmpeg command

**Dialogue / narrative:**
- Run `faster-whisper` for word-level timestamps
- Pad cuts: 120ms before first word, 180ms after last word so consonants
  never clip
- Support J-cuts and L-cuts in the ffmpeg audio filtergraph:
  next clip's audio starts 0.5s under previous clip's video

### 4. Three focused prompts + a critic step

Replace one giant system prompt with separate concerns:

**Director prompt (story arc):** given the brief and atom catalog, output only
a narrative beat sheet — assign atom IDs to beats, not timestamps.

**Editor prompt (shot grammar):** enforce explicit cinematography rules on the
chosen sequence:
- Scale progression: no WS→WS or CU→CU on same subject (jump cut)
- Motion continuity: cut during movement, not after it stops
- Pacing curve: decrease average shot length (ASL) during high-energy beats,
  increase on emotional holds

**Visual critic loop:** render a 360p proxy (ffmpeg `-preset ultrafast -crf 32`,
takes ~2s), extract cut-point pairs as a filmstrip, feed back to vision LLM:
*"flag any jarring jump cuts, dead air, or mismatched pacing"*. Run one
automated revision pass before full-res render.

### 5. Renderer fixes (immediate, low effort)

- **Stop overusing xfade.** ~90% of real cinema editing uses straight cuts.
  Cross-dissolves between every clip makes footage look like a slideshow.
  Reserve `xfade` for scene/time transitions only.
- **Cap B-roll duration.** A 4–6s static shot feels sluggish in a short film.
  Cap action atoms at 1.2–2.8s unless dialogue is actively spoken.
- **Loudness normalization.** Add `loudnorm` filter to the audio chain so
  clips from different recording environments match in perceived volume.
- **J/L-cuts.** Start next clip's audio 0.3–0.5s before the visual cut
  (`adelay` + `acrossfade` in the ffmpeg graph). This is what separates
  broadcast editing from amateur cuts.

---

## Open Research Questions

These are genuinely unsolved problems, not engineering tasks:

**Can a model learn *when* to cut from watching real films?**
FilmGPT (arxiv 2607.14645, June 2025) attempts this — an autoregressive
model trained on 1100 feature films that predicts the next shot from previous
context, the same way a language model predicts the next word. It naturally
learns idioms like establishing→medium→close-up and cutting on action. Whether
the weights are public is unclear. A lighter version trained on the MovieNet
dataset (1100 films, shot/scene annotations, `movienet.github.io`) is
buildable. The question is whether film editing is learnable from pattern
statistics alone, or whether it requires semantic understanding of narrative.

**What does "pacing" mean as a learnable signal?**
Average shot length (ASL) varies from ~12s (1930s studio era) to ~2s (modern
action). But within a single short film, pacing is dynamic — it accelerates
into action, slows on emotion, holds on reveals. No existing model formalizes
this as a time-series prediction problem. Training a small regression head on
ASL-per-scene curves from annotated films could give the planner a pacing
budget per beat.

**How do you evaluate an edit automatically?**
Currently we can't measure whether the output is good without watching it.
Human evaluation is expensive. The closest proxy metrics are: cut frequency vs.
audio energy correlation, shot-scale variety score (did the edit use a range of
scales or repeat the same framing?), and dialogue integrity (did any cuts clip
spoken words?). None of these capture the full picture. An automated edit
quality metric that correlates with human judgment is an open problem.

**When does the LLM help vs. hurt?**
The atom-selection step is sequence prediction over a known discrete set —
this might be better served by a small trained model than a large general LLM.
The narrative framing step (beat sheet, emotional arc) is where LLM reasoning
genuinely helps. The boundary between "use a trained CV/audio model" and "use
an LLM" is not obvious and probably depends on the editing task type.

---

## Related Work

- **TransNetV2** — soCzech/TransNetV2 — shot boundary detection, pretrained
- **CinemaCLIP** — github.com/Synopsis/cinemaclip — 23-head cinema classifier
- **shot_scale** — huggingface.co/aslakey/shot_scale — DinoV2 fine-tune on
  5000 annotated cinema frames
- **what-a-shot** — huggingface.co/szymonrucinski/what-a-shot — ONNX,
  runs on CPU with no PyTorch
- **FilmGPT** — arxiv.org/abs/2607.14645 — autoregressive film editing model
- **MovieNet** — movienet.github.io — 1100-film dataset with shot annotations
- **faster-whisper** — github.com/SYSTRAN/faster-whisper — word-level speech
  timestamps, runs locally
- **librosa** — librosa.org — beat tracking, energy curves, onset detection

---

## Setup

```bash
source .venv/bin/activate
export GROQ_API_KEY="gsk_..."   # console.groq.com/keys — free tier works

# CLI
python video_agent.py "punchy short film, start wide, end on close-up"

# Web UI
streamlit run app.py
# → http://localhost:8501
```

Output: `output/output.mp4`, edit plan: `output/plan.json`

**Naming tip:** filenames are the agent's primary content signal for footage
the vision model hasn't analysed yet. `VID_0032.mp4` → useless.
`archery_aim_close_up.mp4` → shot type, subject, action, all readable.

---

## Dependencies

```
groq          LLM API (planning brain, vision)
ddgs          web search (chat agent only)
requests      HTTP client
streamlit     web UI
ffmpeg        system install — rendering, probing, frame extraction
```

No MoviePy. All compositing runs inside ffmpeg.
