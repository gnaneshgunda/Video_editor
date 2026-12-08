# AI Video Editor Agent

A short film editing agent built from scratch. The core idea: an LLM acts as
the creative director, real computer vision models handle perception, and ffmpeg
renders at native speed. No timeline GUI, no manual keyframes — you give it raw
footage and a rough idea, it gives you a cut.

This started as a learning project to understand AI agents (how an LLM + tools
+ a loop actually work), and grew into something aimed at real short film editing.

---

## What it does

1. **Scans your media** — reads filenames (which you name descriptively),
   resolutions, and durations
2. **Watches the footage** — extracts frames, describes them with a vision
   model, detects silence and scene boundaries
3. **Plans the edit** — an LLM receives the full content analysis and your
   rough idea ("punchy trailer", "dreamy montage", "documentary style"),
   then outputs a structured edit plan: which clips, which trims, which
   transitions, in what order
4. **Renders** — a single ffmpeg filtergraph executes the plan at native C
   speed; portrait/landscape is auto-detected from your majority media
   orientation, and mixed-aspect clips are blur-padded (not cropped)

---

## Project structure

```
agent.py          — the original chat agent (Groq LLM + calculator + web search)
                    shows the core tool-call loop pattern

video_agent.py    — the video editing agent
                    scan → perceive → plan → validate → render

perception.py     — the eyes
                    extract_frames, detect_silence, detect_scene_cuts,
                    describe_frames (vision LLM), describe_image

ffmpeg_render.py  — the hands
                    translates the JSON plan into one ffmpeg filter_complex
                    command; blur-pad aspect correction; xfade transitions;
                    zoompan Ken Burns; audio mixing

app.py            — Streamlit web UI
                    upload media, rename files (names = agent's perception),
                    type rough idea, watch render live, play/download result
```

---

## How to run

```bash
# 1. activate venv and set Groq key
source .venv/bin/activate
export GROQ_API_KEY="gsk_..."   # console.groq.com/keys

# 2. put your footage in input/, name files descriptively
#    e.g. friends_laughing.mp4, wide_shot_sunset.mp4, close_up_hands.jpg

# 3. CLI
python video_agent.py "punchy short film, start wide, end on close-up"

# 4. or the web UI
streamlit run app.py
```

Output lands in `output/output.mp4`. The edit plan is saved to
`output/plan.json` so you can read exactly what the agent decided and why.

**Key naming tip:** filenames are the agent's primary perception channel for
images and low-motion footage. `VID_0032.mp4` tells it nothing.
`archery_aim_close_up.mp4` tells it the subject, action, and shot type.

---

## Architecture: planner / executor

The design is deliberately not a tool-call loop (like `agent.py`). The LLM
never executes anything — it only outputs a JSON plan. A validation layer fixes
or drops malformed entries, then the executor renders deterministically.

```
raw footage
    │
    ├─ ffprobe          → duration, resolution per file
    ├─ ffmpeg scdet     → scene cut timestamps
    ├─ ffmpeg silence   → dead-air ranges to avoid
    └─ vision LLM       → frame-by-frame descriptions, energy scores
    │
    ▼
LLM planner             → JSON edit plan
    │
    ▼
validator               → clamp trims, drop hallucinated filenames, fix transitions
    │
    ▼
ffmpeg filter_complex   → one command, renders at native speed
    │
    ▼
output.mp4
```

The LLM goes from being a blind guesser (picking trims at random) to a
narrative director working from real scene data: what's in each frame, where
the energy peaks, where there's silence, where natural cuts already exist.

---

## The gap: why Claude still edits better

This is worth being honest about. Claude has:
- A large vision model that understands film language, not just object labels
- Long context trained on editing tutorials, film theory, screenplay structure
- Implicit understanding of pacing, shot grammar (wide → medium → close-up),
  and narrative arc

What we have is a text LLM planning from prose descriptions of frames. It
reasons about editing but doesn't *feel* it. The two most important things that
would close this gap aren't prompt engineering — they're better perception
inputs and a brain that understands film language.

---

## Open questions — where this needs to go

These are the real research problems, not engineering tasks:

**1. Shot-type classification**
Right now the LLM receives "two people walking" as a frame description. What
it needs is "medium two-shot, static camera, low energy". Pre-trained models
exist for this:
- `aslakey/shot_scale` on HuggingFace — DinoV2 fine-tuned on 5000 hand-annotated
  cinema frames, predicts extreme_close_up / close_up / medium / full / wide
- `CinemaCLIP` (pip install cinemaclip) — 23 classifier heads: shot scale,
  camera angle, lighting mood, color temperature, composition, motion type.
  Built by cinema domain experts. This alone would transform what the planner
  receives.

**2. Shot boundary detection trained on film**
Our current `scdet` is a pixel-difference heuristic. TransNet V2 is a CNN
trained on 1M+ real film transitions — it catches dissolves and soft cuts
that scdet misses, with millisecond precision.
- GitHub: `soCzech/TransNetV2` — pretrained weights included

**3. A model that actually predicts edits, not just describes shots**
The fundamental open question: given a set of raw footage clips with known
shot types, what cut sequence makes cinematic sense?

**FilmGPT** (arxiv 2607.14645, June 2025) is the closest answer found so far.
It is an autoregressive model trained on 1100 feature films that learns to
predict the next shot from the previous context — the same way a language model
predicts the next word. At inference, it uses footage-constrained decoding to
select real clips from your input rather than generating new frames. It
naturally learns idioms like establishing → medium → close-up, cutting on
action, POV sequences. Whether the weights are public is unclear; if not, a
lighter version trained on MovieNet (1100 films, scene/shot annotations) is
buildable.

**4. Audio-aware cutting**
Human editors cut on beats, dialogue pauses, breath, and ambient sound peaks —
not just on visual content. We detect silence but nothing more. A proper audio
analysis layer (beat tracking, speech/music segmentation, energy envelope)
would let the agent cut the way a music video editor or documentary editor
actually works.

**5. The narrative layer**
Even with perfect shot-type data, the edit still needs a story arc. Where do
you establish the scene? When do you go to close-up? When do you cut away?
These decisions are currently made by a general-purpose LLM with a vague
system prompt. A model fine-tuned on annotated short films — with labeled
narrative beats, pacing decisions, and editor's reasoning — would make
fundamentally better decisions here. This is an open research problem.

**6. Feedback loop**
Currently the agent edits blind: it generates a plan, renders it, done. A
human editor watches the cut, marks what works and what doesn't, and iterates.
Building a feedback loop where the agent can re-plan specific segments based on
rejection notes ("this transition is too slow", "cut earlier here") would be
the step that makes it actually useful in production.

---

## Dependencies

```
groq          — LLM API (planning, vision)
ddgs          — web search (chat agent only)
requests      — HTTP client
streamlit     — web UI
ffmpeg        — system install (rendering, probing, frame extraction)
```

No MoviePy. All video compositing is done inside ffmpeg's C code.

---

## Related work

- **TransNet V2** — soCzech/TransNetV2 (shot boundary detection, pretrained)
- **CinemaCLIP** — github.com/Synopsis/cinemaclip (23-head cinema classifier)
- **shot_scale** — huggingface.co/aslakey/shot_scale (DinoV2 fine-tune)
- **FilmGPT** — arxiv.org/abs/2607.14645 (autoregressive film editing model)
- **MovieNet** — movienet.github.io (1100-film dataset with shot annotations)
- **AutoCut** — huggingface.co/papers/2603.28366 (multimodal ad clipping)
