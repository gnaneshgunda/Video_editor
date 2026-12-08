"""
Video Editing Agent — LLM as planner, ffmpeg as executor.

Drop videos/images (and optional music) into `input/`, then run:

    python video_agent.py "make a fun travel montage"

The LLM inventories the media, reads your idea, and outputs an edit plan.
The executor translates the plan into ONE ffmpeg filtergraph command, so
rendering runs at native C speed (no frame-by-frame Python compositing).
The plan is also saved to output/plan.json for the web UI to display.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

INPUT_DIR  = Path(os.environ.get("VIDAGENT_INPUT_DIR",  "input"))
OUTPUT_DIR = Path(os.environ.get("VIDAGENT_OUTPUT_DIR", "output"))
GROQ_MODEL = os.environ.get("AGENT_MODEL", "openai/gpt-oss-120b")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FPS = 24

# ------------------------------------------------------------ media scan ----

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}


def probe(path: Path, entries: str) -> str:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", entries,
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def probe_has_audio(path: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    return bool(out.stdout.strip())


def scan_media() -> dict:
    """Inventory the LLM 'sees'. Filenames carry the content meaning."""
    inventory = {"videos": [], "images": [], "music": []}
    for p in sorted(INPUT_DIR.iterdir()):
        meaning = p.stem.replace("_", " ").replace("-", " ")
        if p.suffix.lower() in VIDEO_EXT:
            w, h = (probe(p, "stream=width,height").split(",") + ["0", "0"])[:2]
            inventory["videos"].append(
                {"file": p.name, "name_meaning": meaning,
                 "duration_sec": round(float(probe(p, "format=duration")), 1),
                 "resolution": f"{w}x{h}"})
        elif p.suffix.lower() in IMAGE_EXT:
            w, h = (probe(p, "stream=width,height").split(",") + ["0", "0"])[:2]
            inventory["images"].append(
                {"file": p.name, "name_meaning": meaning,
                 "resolution": f"{w}x{h}"})
        elif p.suffix.lower() in AUDIO_EXT:
            inventory["music"].append({"file": p.name})
    return inventory


# ------------------------------------------------------------- the brain ----

SYSTEM_PROMPT = """You are a film editor. You receive an inventory of media files
(videos with durations, images, optional music) and the user's rough idea.
You reply with ONLY a JSON object (no markdown, no explanation) shaped like:

{
  "title": "short opening title text or empty string",
  "orientation": "landscape" or "portrait",
  "sequence": [
    {
      "source": "exact filename from inventory",
      "start": 0.0,
      "end": 4.0,
      "duration": 3.0,
      "caption": "optional caption for this clip",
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
- You also receive CONTENT ANALYSIS per video: frame descriptions
  (what's happening + energy 0-10 + dead_air flag), silent audio ranges,
  and scene-cut times. USE IT: cut away dead_air/silent moments, prefer
  high-energy ranges, snap trims to scene_cut_times. Do NOT invent moments
  that aren't there; cut what the analysis actually shows.
- FILENAMES also carry meaning (name_meaning); numbers in names
  (01_, part2) suggest intended order.
- The SAME file may appear MULTIPLE times with different trims. Intercutting
  (video1, video2, back to video1...) builds rhythm.
- CAPTIONS: do NOT add any captions unless the user explicitly asks for them.
  If the user asks, use at most 2, only where they add real meaning, and
  only write what you actually know from the filename or content analysis —
  never invent scene descriptions like "sunset" or "golden hour" unless that
  is literally in the filename or frame description. Leave "caption" out of
  every entry by default.
- "start"/"end" trim a video (seconds, within its duration; both optional).
- "duration" is required for images (2-6s). "zoom" (Ken Burns) is for images
  and static shots. "speed" 0.5-2.0. "bw" = black & white. "volume" 0.0-1.0.
- "music_volume" 0.0-0.6; include even if no music exists.
- Choose "orientation" from resolutions: mostly tall clips -> portrait.
- OUTPUT LENGTH RULE (most important): the user message tells you the total
  raw footage duration. Your output must use AT LEAST 60% of that. If the
  total raw footage is 3 minutes, the output must be at least 1m48s. Only
  cut dead air, silence, and blurry/shaky moments — keep everything else.
  Do not arbitrarily trim to a "highlight reel" unless the user explicitly
  asks for one.
- Number of sequence entries: use as many as needed to cover the footage.
  There is no upper limit. For 3 minutes of footage expect 20-60 entries.
- If the user gave instructions, follow them; otherwise assemble the footage
  as a clean, well-paced edit that keeps most of what was shot.
- Respond with JSON only."""


def parse_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def ask_brain(inventory: dict, idea: str, content: dict = None) -> dict:
    total_raw = sum(v["duration_sec"] for v in inventory["videos"])
    target_min = round(total_raw * 0.6, 1)
    user_msg = (
        f"TOTAL RAW FOOTAGE: {total_raw:.1f}s "
        f"({total_raw/60:.1f} min). "
        f"Output must be at least {target_min:.1f}s ({target_min/60:.1f} min).\n\n"
        f"MEDIA INVENTORY:\n{json.dumps(inventory, indent=1)}\n\n"
        f"CONTENT ANALYSIS (watched frames, silence, scene cuts):\n"
        f"{json.dumps(content, indent=1)}\n\n"
        f"USER'S ROUGH IDEA: {idea or '(none given — assemble all footage into a clean edit)'}"
    )
    api_key = os.environ.get("GROQ_API_KEY")
    if api_key:
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": GROQ_MODEL,
                      "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": user_msg}],
                      "temperature": 0.7, "max_tokens": 2000},
                timeout=120)
            r.raise_for_status()
            print(f"[plan] LLM: {GROQ_MODEL}")
            return parse_json(r.json()["choices"][0]["message"]["content"])
        except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
            print(f"[plan] Groq failed ({e.__class__.__name__}); trying Ollama...")
    else:
        print("[plan] no GROQ_API_KEY, trying Ollama...")

    try:
        r = requests.post(
            "http://localhost:11434/api/chat",
            json={"model": os.environ.get("VID_AGENT_MODEL", "llama3.2:3b"),
                  "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": user_msg}],
                  "format": "json", "stream": False,
                  "options": {"temperature": 0.7, "num_ctx": 8192}},
            timeout=300)
        r.raise_for_status()
        print("[plan] LLM: local Ollama")
        return parse_json(r.json()["message"]["content"])
    except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
        sys.exit(f"No brain available (Groq/Ollama both failed: {e}).")


def validate_plan(plan: dict, inventory: dict, idea: str = "") -> dict:
    """Fix what we can, drop what we can't, before rendering."""
    if not isinstance(plan.get("sequence"), list) or not plan["sequence"]:
        sys.exit("Plan has no sequence entries.")

    known = {v["file"]: v["duration_sec"] for v in inventory["videos"]}
    for i in inventory["images"]:
        known[i["file"]] = None

    user_wants_captions = any(w in idea.lower()
        for w in ("caption", "text", "title", "subtitle", "label", "write"))

    clean, used_files = [], set()
    for idx, item in enumerate(plan["sequence"]):
        src = str(item.get("source", ""))
        if src not in known:
            print(f"[plan] drop entry {idx}: unknown source {src!r}")
            continue
        dur = known[src]
        if dur is not None:
            s = max(0.0, float(item.get("start") or 0))
            e = item.get("end")
            e = min(dur, float(e)) if e is not None else dur
            if e - s < 0.4:
                s, e = max(0, dur - 1.0), dur
            item["start"], item["end"] = s, e
        item["speed"] = min(2.0, max(0.5, float(item.get("speed") or 1.0)))
        item["volume"] = min(1.0, max(0.0, float(item.get("volume", 1.0))))
        tr = item.get("transition", "cut")
        item["transition"] = tr if tr in ("cut", "fade", "crossfade", "dip") else "cut"
        if not item.get("caption") or not user_wants_captions:
            item.pop("caption", None)
        clean.append(item)
        used_files.add(src)

    for m in set(known) - used_files:
        print(f"[plan] note: {m} not used")

    if not clean:
        sys.exit("All plan entries invalid.")
    plan["sequence"] = clean
    plan.setdefault("title", "")
    # Strip title unless user asked for one
    if not user_wants_captions:
        plan["title"] = ""
    plan.setdefault("orientation", "landscape")
    plan.setdefault("music_volume", 0.25)

    # Warn if the LLM discarded most of the footage
    total_raw = sum(v["duration_sec"] for v in inventory["videos"])
    planned = sum(
        float(it.get("end", 0) or 0) - float(it.get("start") or 0)
        if known.get(it["source"]) is not None
        else float(it.get("duration") or 3)
        for it in clean
    )
    if total_raw > 30 and planned < total_raw * 0.4:
        print(f"[plan] WARNING: plan covers only {planned:.0f}s of "
              f"{total_raw:.0f}s raw footage ({planned/total_raw*100:.0f}%). "
              f"Consider adding a more specific idea or the agent trimmed too aggressively.")
    return plan


# ------------------------------------------------------------- executor ----

def est_duration(plan) -> float:
    total = 2.2 if str(plan.get("title") or "").strip() else 0.0
    for it in plan["sequence"]:
        src = it["source"]
        if src.endswith(tuple(sorted(VIDEO_EXT))):
            total += float(it.get("end", 0) or 0) - float(it.get("start") or 0)
        else:
            total += float(it.get("duration") or 3)
    return total


def main():
    if not INPUT_DIR.exists() or not any(INPUT_DIR.iterdir()):
        sys.exit("Put some videos/images in ./input first.")
    idea = ""
    if (INPUT_DIR / "idea.txt").exists():
        idea = (INPUT_DIR / "idea.txt").read_text().strip()
    if len(sys.argv) > 1:
        idea = (idea + "\n" if idea else "") + " ".join(sys.argv[1:])

    inventory = scan_media()
    if not (inventory["videos"] or inventory["images"]):
        sys.exit("No videos/images in ./input.")

    print(f"[scan] {len(inventory['videos'])} videos, "
          f"{len(inventory['images'])} images, "
          f"{len(inventory['music'])} music file(s)")

    content = {}
    try:
        from perception import perceive
        content = perceive(inventory, INPUT_DIR)
    except Exception as e:
        print(f"[perception] skipped ({e.__class__.__name__}: {e})")

    plan = validate_plan(ask_brain(inventory, idea, content), inventory, idea)

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"[plan] {len(plan['sequence'])} clips, "
          f"~{est_duration(plan):.0f}s (saved output/plan.json)")

    W, H = (720, 1280) if str(plan["orientation"]).startswith("p") else (1280, 720)
    # aspect-ratio safety: force output orientation to the media majority
    from ffmpeg_render import majority_orientation
    if majority_orientation(inventory) == "portrait" and H < W:
        W, H = 720, 1280
        print("[render] forcing portrait (majority of media is portrait)")
    elif majority_orientation(inventory) == "landscape" and W < H:
        W, H = 1280, 720
        print("[render] forcing landscape (majority of media is landscape)")

    t0 = time.time()
    from ffmpeg_render import render
    out = render(plan, inventory, W, H, INPUT_DIR)
    print(f"[render] done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
