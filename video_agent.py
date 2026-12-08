"""
Video Editing Agent — LLM as planner, MoviePy as executor.

Drop videos/images (and optionally a music mp3/wav) into `input/`,
optionally write your rough idea in input/idea.txt, then run:

    python video_agent.py "make a fun travel montage"

The local LLM (Ollama) inventories the media, reads your idea,
and outputs an edit plan (order, trims, transitions, captions, effects).
Python then renders the plan to output/output.mp4 with MoviePy.

If Ollama isn't running, it falls back to the Groq API (GROQ_API_KEY).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests
from moviepy import (AudioFileClip, ColorClip, CompositeAudioClip, CompositeVideoClip,
                     ImageClip, TextClip, VideoFileClip, afx, concatenate_videoclips, vfx)

INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = os.environ.get("VID_AGENT_MODEL", "llama3.2:3b")
GROQ_MODEL = os.environ.get("AGENT_MODEL", "openai/gpt-oss-120b")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
TRANS_DUR = 0.7  # seconds for fades/crossfades

# ------------------------------------------------------------ media scan ----

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}


def probe(path: Path, entries: str) -> str:
    """Ask ffprobe for a value like duration or height."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", entries,
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def probe_duration(path: Path) -> float:
    return float(probe(path, "format=duration"))


def probe_resolution(path: Path):
    out = probe(path, "stream=width,height").splitlines()
    if not out or not out[0]:
        return None
    w, h = out[0].split(",")
    return int(w), int(h)


def scan_media() -> dict:
    """Build the inventory the LLM will 'see'.

    Filenames are the content signal: the user is encouraged to name
    files descriptively (beach_sunset.mp4, birthday_cake.jpg), and the
    LLM infers what each clip shows from the name.
    """
    inventory = {"videos": [], "images": [], "music": []}
    for p in sorted(INPUT_DIR.iterdir()):
        if p.suffix.lower() in VIDEO_EXT:
            res = probe_resolution(p) or (0, 0)
            inventory["videos"].append(
                {"file": p.name,
                 "name_meaning": p.stem.replace("_", " ").replace("-", " "),
                 "duration_sec": round(probe_duration(p), 1),
                 "resolution": f"{res[0]}x{res[1]}"})
        elif p.suffix.lower() in IMAGE_EXT:
            res = probe_resolution(p) or (0, 0)
            inventory["images"].append(
                {"file": p.name,
                 "name_meaning": p.stem.replace("_", " ").replace("-", " "),
                 "resolution": f"{res[0]}x{res[1]}"})
        elif p.suffix.lower() in AUDIO_EXT:
            inventory["music"].append({"file": p.name})
    return inventory


# ------------------------------------------------------------- the brain ----

SYSTEM_PROMPT = """You are a film editor. You receive an inventory of media files
(videos with durations, images, optional music) and the user's rough idea.
You reply with ONLY a JSON object (no markdown, no explanation) shaped like:

{
  "title": "short opening title text",
  "orientation": "landscape" or "portrait",
  "sequence": [
    {
      "source": "exact filename from inventory",
      "start": 0.0,
      "end": 4.0,
      "duration": 3.0,
      "caption": "optional short caption shown over this clip",
      "transition": "cut" or "fade" or "crossfade" or "dip",
      "zoom": false,
      "speed": 1.0,
      "bw": false,
      "volume": 1.0
    }
  ],
  "music_volume": 0.25
}

Rules:
- FILENAMES TELL YOU WHAT EACH CLIP SHOWS. The user names files
  descriptively: "beach_sunset.mp4" is a beach at sunset, "friends_laughing"
  is people laughing. Use `name_meaning` to understand content, pick the
  story order, write fitting captions, and match transitions to mood
  (e.g. crossfade for dreamy, cut for energy, dip for chapter change).
- Numbers in names like "01_", "part2" suggest the intended order — respect them.
- The SAME file may appear in the sequence MULTIPLE times with DIFFERENT
  trims. Intercutting is encouraged: e.g. video1 0-3s, then video2 1-4s,
  then video1 4-6s, then a reaction shot, back to video1... Build rhythm.
- Pick the most visually interesting moments of each video; skip dead air.
- "start"/"end" trim a video (seconds, within its duration; both optional).
- "duration" is required for images (2-6s) and sets the image display time.
- "transition" is how this clip HANDS OFF to the next; last clip's is ignored.
- "zoom" (slow Ken Burns push-in) is best on images and static shots.
- "speed" < 1 is slow motion (0.5 = half speed); "bw" is black & white;
  "volume" 0.0-1.0 controls that clip's own audio.
- "music_volume" 0.0-0.6; include the key even if no music file exists.
- Choose "orientation" from the resolutions: if most clips are taller than
  wide, use "portrait"; if wider, "landscape".
- Use every media file at least once. 6-20 sequence entries is good.
- If the user gave instructions, follow them. If not, you have creative freedom.
- Total length 15-60 seconds. Respond with JSON only."""


def ask_brain(inventory: dict, idea: str) -> dict:
    """Call the LLM (Groq API first, local Ollama fallback) and return the plan."""
    user_msg = (
        f"MEDIA INVENTORY:\n{json.dumps(inventory, indent=1)}\n\n"
        f"USER'S ROUGH IDEA: {idea or '(none given — you decide the style)'}"
    )
    plan = None

    # --- primary: Groq cloud API (fast, no local setup) ---
    api_key = os.environ.get("GROQ_API_KEY")
    if api_key:
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.7,
                    "max_tokens": 2000,
                },
                timeout=120,
            )
            r.raise_for_status()
            plan = parse_json(r.json()["choices"][0]["message"]["content"])
            print(f"[brain] plan from Groq ({GROQ_MODEL})")
        except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
            print(f"[brain] Groq failed ({e}), trying local Ollama...")
    else:
        print("[brain] no GROQ_API_KEY, trying local Ollama...")

    # --- fallback: local Ollama (offline, slower, weaker model) ---
    if plan is None:
        try:
            r = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.7, "num_ctx": 8192},
                },
                timeout=300,
            )
            r.raise_for_status()
            plan = parse_json(r.json()["message"]["content"])
            print(f"[brain] plan from local Ollama ({OLLAMA_MODEL})")
        except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
            sys.exit(
                f"No brain available. Neither Groq nor Ollama worked.\nLast error: {e}\n"
                "Export GROQ_API_KEY, or install Ollama: https://ollama.com"
            )

    return validate_plan(plan, inventory)


def parse_json(text: str) -> dict:
    """Extract a JSON object even if the model wrapped it in prose/markdown."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def validate_plan(plan: dict, inventory: dict) -> dict:
    """Sanity-check the LLM's plan before rendering: fix what we can, drop what we can't."""
    if not isinstance(plan.get("sequence"), list) or not plan["sequence"]:
        sys.exit("Plan has no sequence entries.")

    known = {}
    for v in inventory["videos"]:
        known[v["file"]] = v["duration_sec"]
    for i in inventory["images"]:
        known[i["file"]] = None  # images: no fixed duration

    clean, seen_sources = [], set()
    for idx, item in enumerate(plan["sequence"]):
        src = str(item.get("source", ""))
        if src not in known:
            print(f"  [plan] dropping entry {idx}: unknown source {src!r}")
            continue
        dur = known[src]
        if dur is not None:  # video: clamp trims
            s = max(0.0, float(item.get("start") or 0))
            e = item.get("end")
            e = min(dur, float(e)) if e is not None else dur
            if e - s < 0.4:
                s = max(0, dur - 1.0)
                e = dur
            item["start"], item["end"] = s, e
        item.setdefault("transition", "cut")
        item["transition"] = item["transition"] if item["transition"] in ("cut", "fade", "crossfade", "dip") else "cut"
        clean.append(item)
        seen_sources.add(src)

    missing = set(known) - seen_sources
    for m in missing:
        print(f"  [plan] note: {m!r} was not used by the LLM")

    if not clean:
        sys.exit("All plan entries were invalid.")
    plan["sequence"] = clean
    plan.setdefault("title", "")
    plan.setdefault("orientation", "landscape")
    plan.setdefault("music_volume", 0.25)
    return plan


# ------------------------------------------------------------- executor ----

def clip_resolution(clip):
    w, h = clip.size
    return w, h


def fit_to(clip, W, H):
    """Resize + center-crop so the clip exactly fills W x H."""
    w, h = clip.size
    scale = max(W / w, H / h)
    clip = clip.resized(scale)
    w, h = clip.size
    x, y = (w - W) // 2, (h - H) // 2
    return clip.cropped(x1=x, y1=y, x2=x + W, y2=y + H)


def build_clip(item, W, H, source_map):
    """Turn one plan entry into a MoviePy clip."""
    path = source_map[item["source"]]
    ext = path.suffix.lower()
    duration = float(item.get("duration") or 3)

    if ext in VIDEO_EXT:
        clip = VideoFileClip(str(path), audio=True)
        s = float(item.get("start") or 0)
        e = item.get("end")
        if e is not None:
            e = min(float(e), clip.duration)
            clip = clip.subclipped(s, e)
        if item.get("speed") and float(item["speed"]) != 1.0:
            clip = clip.with_effects([vfx.MultiplySpeed(float(item["speed"]))])
    else:
        clip = ImageClip(str(path)).with_duration(duration)

    clip = fit_to(clip, W, H)

    if item.get("zoom"):
        try:
            clip = clip.resized(lambda t: 1 + 0.045 * t / max(clip.duration, 1))
        except Exception:
            pass
    if item.get("bw"):
        clip = clip.with_effects([vfx.BlackAndWhite()])

    # clip audio volume
    vol = float(item.get("volume") if item.get("volume") is not None else 1.0)
    if clip.audio is not None and vol != 1.0:
        clip = clip.with_audio(clip.audio.with_effects([afx.MultiplyVolume(max(vol, 0.0001))]))

    # caption overlay
    caption = item.get("caption")
    if caption:
        try:
            txt = (TextClip(font=FONT, text=str(caption), font_size=int(H * 0.045),
                           color="white", stroke_width=2, stroke_color="black",
                           method="caption", size=(int(W * 0.86), None))
                   .with_position(("center", 0.86), relative=True)
                   .with_duration(clip.duration))
            clip = CompositeVideoClip([clip, txt], size=clip.size)
        except Exception as e:
            print(f"  (caption skipped: {e})")

    return clip


def apply_transition(prev, cur, kind, W, H):
    """Combine two clips honoring the outgoing transition of `prev`."""
    kind = (kind or "cut").lower()
    if kind == "crossfade":
        cur = cur.with_start(prev.duration - TRANS_DUR).with_effects([vfx.CrossFadeIn(TRANS_DUR)])
        return CompositeVideoClip([prev, cur], size=(W, H)).with_duration(
            prev.duration + cur.duration - TRANS_DUR)
    if kind == "dip":  # fade out to black, then in from black
        prev = prev.with_effects([vfx.FadeOut(TRANS_DUR)])
        cur = cur.with_effects([vfx.FadeIn(TRANS_DUR)])
    elif kind == "fade":  # crossfade plus end-fades on the pair
        prev = prev.with_effects([vfx.FadeOut(TRANS_DUR)])
        cur = cur.with_effects([vfx.FadeIn(TRANS_DUR)])
    return concatenate_videoclips([prev, cur], method="compose")


def render(plan, inventory, W, H):
    source_map = {p.name: p for p in INPUT_DIR.iterdir()}
    seq = plan["sequence"]
    print(f"[render] {len(seq)} clips, {W}x{H}, title: {plan.get('title','')!r}")

    # title card
    title = plan.get("title") or ""
    title_clip = None
    if title.strip():
        bg = ColorClip(size=(W, H), color=(10, 10, 12)).with_duration(2.2)
        txt = (TextClip(font=FONT, text=str(title), font_size=int(H * 0.07), color="white")
               .with_position("center").with_duration(2.2))
        txt = txt.with_effects([vfx.FadeIn(0.6), vfx.FadeOut(0.5)])
        title_clip = CompositeVideoClip([bg, txt], size=(W, H))

    clips = [build_clip(it, W, H, source_map) for it in seq]

    # stitch transitions left-to-right
    final = clips[0]
    for i, nxt in enumerate(clips[1:], start=1):
        kind = seq[i - 1].get("transition")
        final = apply_transition(final, nxt, kind, W, H)
    final = final.with_effects([vfx.FadeOut(0.8)])

    if title_clip is not None:
        final = concatenate_videoclips([title_clip, final], method="compose")

    # background music
    if inventory["music"]:
        music = AudioFileClip(str(INPUT_DIR / inventory["music"][0]["file"]))
        mv = float(plan.get("music_volume", 0.25))
        if final.duration > music.duration:
            music = music.with_effects([afx.AudioLoop(duration=final.duration)])
        else:
            music = music.subclipped(0, final.duration)
        music = music.with_effects([afx.MultiplyVolume(mv), afx.AudioFadeOut(1.5)])
        mixed = CompositeAudioClip([final.audio, music]) if final.audio else music
        final = final.with_audio(mixed)

    OUTPUT_DIR.mkdir(exist_ok=True)
    out = OUTPUT_DIR / "output.mp4"
    final.write_videofile(str(out), fps=24, codec="libx264", audio_codec="aac",
                          preset="medium", threads=os.cpu_count() or 4)
    return out


def main():
    if not INPUT_DIR.exists() or not any(INPUT_DIR.iterdir()):
        sys.exit("Put some videos/images in the ./input folder first.")

    idea = ""
    idea_file = INPUT_DIR / "idea.txt"
    if idea_file.exists():
        idea = idea_file.read_text().strip()
    if len(sys.argv) > 1:
        idea = (idea + "\n" if idea else "") + " ".join(sys.argv[1:])

    inventory = scan_media()
    if not (inventory["videos"] or inventory["images"]):
        sys.exit("No videos or images found in ./input.")

    print("[scan]", json.dumps(inventory, indent=1))
    plan = ask_brain(inventory, idea)
    print("[plan]", json.dumps(plan, indent=1))

    W, H = (1080, 1920) if str(plan.get("orientation", "landscape")).startswith("p") else (1920, 1080)
    # cap resolution for render speed
    W, H = int(W * 720 / H), 720

    t0 = time.time()
    out = render(plan, inventory, W, H)
    print(f"\nDone in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
