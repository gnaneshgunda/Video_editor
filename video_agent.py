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
- CAPTIONS: allowed, but only write what you actually know from the filename
  or frame description. `archery_practice.mp4` → caption "Archery practice" is
  fine. Never invent poetic descriptions like "golden hour", "sunset memories",
  or "new beginnings" unless those words are literally in the filename or frame
  analysis. Use at most one caption per 10 seconds of output. Leave "caption"
  out when you have nothing concrete to say. Use "" for title unless the user
  asks for one.
- "start"/"end" trim a video (seconds, within its duration; both optional).
- "duration" is required for images (2-6s). "zoom" (Ken Burns) is for images
  and static shots. "speed" 0.5-2.0. "bw" = black & white. "volume" 0.0-1.0.
- "music_volume" 0.0-0.6; include even if no music exists.
- Choose "orientation" from resolutions: mostly tall clips -> portrait.
- OUTPUT LENGTH RULE (most important): the user message tells you the total
  raw footage duration and a DURATION GUIDANCE note. Follow that note exactly.
  If the idea is a trailer/highlight → 30-90s is correct.
  If the idea is a full assembly → use 80%+ of the footage.
  If no idea is given → use 60%+ of the footage as a clean edit.
  Never default to 15-30s just because that feels like a "highlight reel".
- Number of sequence entries: use as many as needed. No upper limit.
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

    # Infer edit style from the user's idea to set a sensible duration target
    idea_lower = (idea or "").lower()
    if any(w in idea_lower for w in ("trailer", "teaser", "highlight", "reel",
                                      "short", "quick", "best of", "top")):
        style = "trailer"
        target_note = (
            f"This is a TRAILER/HIGHLIGHT edit. Target 30-90 seconds. "
            f"Pick only the best moments — aggressive trimming is correct here."
        )
    elif any(w in idea_lower for w in ("full", "everything", "all", "complete",
                                        "whole", "assembly", "rough cut")):
        style = "full"
        target_note = (
            f"This is a FULL ASSEMBLY edit. Use at least 80% of the raw footage "
            f"({total_raw * 0.8:.0f}s). Only cut dead air and silence."
        )
    elif not idea_lower.strip():
        style = "auto"
        target_note = (
            f"No specific style given. Make a clean edit using at least 60% of "
            f"the raw footage ({total_raw * 0.6:.0f}s of {total_raw:.0f}s total). "
            f"Cut dead air and silence but keep the substance."
        )
    else:
        style = "custom"
        target_note = (
            f"Follow the user's idea. Total raw footage is {total_raw:.0f}s "
            f"({total_raw/60:.1f} min). Match the output length to what the "
            f"idea calls for — if it implies a short cut, make it short; if it "
            f"implies a full edit, use most of the footage."
        )

    user_msg = (
        f"TOTAL RAW FOOTAGE: {total_raw:.1f}s ({total_raw/60:.1f} min)\n"
        f"DURATION GUIDANCE: {target_note}\n\n"
        f"MEDIA INVENTORY:\n{json.dumps(inventory, indent=1)}\n\n"
        f"CONTENT ANALYSIS (watched frames, silence, scene cuts):\n"
        f"{json.dumps(content, indent=1)}\n\n"
        f"USER'S IDEA: {idea or '(none — make a clean full edit)'}"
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
        # Strip captions that look like hallucinated filler.
        # Keep captions that contain words actually from the filename.
        caption = item.get("caption", "")
        if caption:
            FILLER = {"sunset", "sunrise", "golden hour", "new beginnings",
                      "memories", "journey", "adventure", "magic", "dream",
                      "beautiful", "amazing", "wonderful", "lovely", "glory"}
            caption_words = set(caption.lower().split())
            src_words = set(item["source"].replace("_"," ").replace("-"," ").lower().split())
            # keep if any caption word appears in the filename, else check filler
            if not (caption_words & src_words) and (caption_words & FILLER):
                item.pop("caption", None)
        elif not caption:
            item.pop("caption", None)
        clean.append(item)
        used_files.add(src)

    for m in set(known) - used_files:
        print(f"[plan] note: {m} not used")

    if not clean:
        sys.exit("All plan entries invalid.")
    plan["sequence"] = clean
    plan.setdefault("title", "")
    # Strip title only if it's empty or pure filler
    TITLE_FILLER = {"sunset memories", "golden moments", "our journey",
                    "new beginnings", "the adventure", "beautiful moments",
                    "memories", "highlights", "our story"}
    if plan["title"].strip().lower() in TITLE_FILLER and not user_wants_captions:
        plan["title"] = ""
    plan.setdefault("orientation", "landscape")
    plan.setdefault("music_volume", 0.25)

    # Warn if the LLM discarded most of the footage unexpectedly
    total_raw = sum(v["duration_sec"] for v in inventory["videos"])
    planned = sum(
        float(it.get("end", 0) or 0) - float(it.get("start") or 0)
        if known.get(it["source"]) is not None
        else float(it.get("duration") or 3)
        for it in clean
    )
    idea_lower = (idea or "").lower()
    is_trailer = any(w in idea_lower for w in
                     ("trailer", "teaser", "highlight", "reel", "short", "quick"))
    threshold = 0.2 if is_trailer else 0.5
    if total_raw > 30 and planned < total_raw * threshold:
        print(f"[plan] WARNING: plan covers only {planned:.0f}s of "
              f"{total_raw:.0f}s raw footage ({planned/total_raw*100:.0f}%). "
              f"{'(trailer mode — expected)' if is_trailer else 'LLM trimmed too aggressively.'}")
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


def _resolve_orientation(plan, inventory):
    from ffmpeg_render import majority_orientation
    W, H = (720, 1280) if str(plan["orientation"]).startswith("p") else (1280, 720)
    if majority_orientation(inventory) == "portrait" and H < W:
        W, H = 720, 1280
        print("[render] forcing portrait")
    elif majority_orientation(inventory) == "landscape" and W < H:
        W, H = 1280, 720
        print("[render] forcing landscape")
    return W, H


TWEAK_PROMPT = """You are a video editor assistant. The user has an existing edit plan (JSON)
and wants a small change. Apply ONLY the requested change and return the full updated
plan as JSON. Do not change anything else. Reply with JSON only."""


def apply_tweak(plan: dict, tweak: str, inventory: dict) -> dict:
    """Ask the LLM to apply a small natural-language change to an existing plan."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY not set.")
    msg = (f"CURRENT PLAN:\n{json.dumps(plan, indent=1)}\n\n"
           f"AVAILABLE FILES: {[v['file'] for v in inventory['videos']] + [i['file'] for i in inventory['images']]}\n\n"
           f"REQUESTED CHANGE: {tweak}")
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": GROQ_MODEL,
              "messages": [{"role": "system", "content": TWEAK_PROMPT},
                           {"role": "user", "content": msg}],
              "temperature": 0.3, "max_tokens": 3000},
        timeout=120)
    r.raise_for_status()
    return parse_json(r.json()["choices"][0]["message"]["content"])


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("idea", nargs="?", default="")
    parser.add_argument("--plan-only",    action="store_true",
                        help="Generate plan.json only, do not render")
    parser.add_argument("--render-only",  action="store_true",
                        help="Render from existing plan.json, skip planning")
    parser.add_argument("--tweak",        default="",
                        help="Natural-language change to apply to existing plan")
    parser.add_argument("--current-plan", default="",
                        help="Current plan JSON string (used with --tweak)")
    args = parser.parse_args()

    idea = ""
    if (INPUT_DIR / "idea.txt").exists():
        idea = (INPUT_DIR / "idea.txt").read_text().strip()
    if args.idea:
        idea = (idea + "\n" if idea else "") + args.idea

    # ---- render-only mode ----
    if args.render_only:
        pf = OUTPUT_DIR / "plan.json"
        if not pf.exists():
            sys.exit("No plan.json found. Generate a plan first.")
        plan = json.loads(pf.read_text())
        inventory = scan_media()
        W, H = _resolve_orientation(plan, inventory)
        t0 = time.time()
        from ffmpeg_render import render
        out = render(plan, inventory, W, H, INPUT_DIR)
        print(f"[render] done in {time.time()-t0:.0f}s -> {out}")
        return

    # ---- tweak mode ----
    if args.tweak:
        pf = OUTPUT_DIR / "plan.json"
        current = json.loads(args.current_plan) if args.current_plan else \
                  json.loads(pf.read_text()) if pf.exists() else None
        if not current:
            sys.exit("No current plan to tweak.")
        inventory = scan_media()
        updated = validate_plan(apply_tweak(current, args.tweak, inventory),
                                inventory, idea)
        OUTPUT_DIR.mkdir(exist_ok=True)
        pf.write_text(json.dumps(updated, indent=1))
        print(f"[tweak] applied: {args.tweak}")
        return

    # ---- normal / plan-only mode ----
    if not INPUT_DIR.exists() or not any(INPUT_DIR.iterdir()):
        sys.exit("Put some videos/images in ./input first.")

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

    if args.plan_only:
        return  # Assisted mode: stop here, let the UI show the plan

    W, H = _resolve_orientation(plan, inventory)
    t0 = time.time()
    from ffmpeg_render import render
    out = render(plan, inventory, W, H, INPUT_DIR)
    print(f"[render] done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
