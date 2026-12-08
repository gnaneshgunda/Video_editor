"""
Perception: the agent's eyes.

For each video: extract ~1 frame/sec, send them to a vision LLM for
timestamps + descriptions + energy + dead-air flags. Also detect silence
and scene cuts with ffmpeg. The planner then cuts based on CONTENT, not
guesswork.
"""

import base64
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import requests

GROQ_VISION_MODEL = os.environ.get("VISION_MODEL", "qwen/qwen3.6-27b")
VISION_PROMPT = """You are analyzing frames of a video, one frame per second.
For EACH numbered frame, output one JSON object:
{"i": <frame number>, "desc": "<what is happening, one line>",
 "energy": <0-10 how interesting/dynamic>, "dead_air": <true if idle,
  blurry, or nothing happening>}
Reply with ONLY a JSON array, no prose."""


def extract_frames(path: Path, tmp: Path, fps: float = 1.0, max_frames: int = 14):
    """Pull ~1 frame/sec as small jpgs; return [(timestamp, jpg path)]."""
    frames = []
    for i in range(max_frames):
        t = i / fps
        out = tmp / f"f{i:03d}.jpg"
        r = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path),
             "-frames:v", "1", "-vf", "scale=384:-2", "-q:v", "5", str(out)],
            capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            break
        frames.append((t, out))
    return frames


def detect_silence(path: Path) -> list:
    """Ranges where the audio is essentially silent."""
    r = subprocess.run(
        ["ffmpeg", "-i", str(path), "-af", "silencedetect=noise=-35dB:d=0.4",
         "-f", "null", "-"], capture_output=True, text=True)
    starts = re.findall(r"silence_start: ([\d.]+)", r.stderr)
    ends = re.findall(r"silence_end: ([\d.]+)", r.stderr)
    out = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else None
        out.append([float(s), float(e) if e else None])
    return out


def detect_scene_cuts(path: Path, threshold: float = 20) -> list:
    r = subprocess.run(
        ["ffmpeg", "-i", str(path), "-vf", f"scdet=threshold={threshold}",
         "-f", "null", "-"], capture_output=True, text=True)
    return [float(m) for m in re.findall(r"scene_change.* time:([\d.]+)", r.stderr)]


def _b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def describe_frames(frames, api_key) -> list:
    """Ask the vision model about all frames of one video, in batches."""
    if not frames or not api_key:
        return []
    out = []
    B = 8  # images per request
    for b in range(0, len(frames), B):
        batch = frames[b : b + B]
        content = [{"type": "text",
                    "text": VISION_PROMPT + f"\n(Frame numbers {b+1}..{b+len(batch)}, "
                    f"each ~1s apart. Timestamps: "
                    + ", ".join(f"#{b+j+1}@{t:.1f}s" for j, (t, _) in enumerate(batch))
                    + ")"}]
        for _, fp in batch:
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{_b64(fp)}"}})
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": GROQ_VISION_MODEL,
                      "messages": [{"role": "user", "content": content}],
                      "temperature": 0.2, "max_tokens": 2000},
                timeout=180)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
            m = re.search(r"\[.*\]", text, re.S)
            if m:
                out.extend(json.loads(m.group(0)))
        except Exception as e:
            print(f"[perception] vision call failed: {e.__class__.__name__} {e}")
    return out


def describe_image(path: Path, api_key) -> str:
    if not api_key:
        return ""
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": GROQ_VISION_MODEL,
                  "messages": [{"role": "user", "content": [
                      {"type": "text", "text": "Describe this image in one line. Reply with the description only."},
                      {"type": "image_url",
                       "image_url": {"url": f"data:image/jpeg;base64,{_b64(path)}"}}]}],
                  "temperature": 0.2, "max_tokens": 100},
            timeout=120)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"[perception] image vision failed: {e.__class__.__name__}")
        return ""


def perceive(inventory: dict, input_dir: Path) -> dict:
    """Watch every video and image. Returns per-file content understanding."""
    api_key = os.environ.get("GROQ_API_KEY")
    content = {}
    tmp = Path(tempfile.mkdtemp(prefix="vidagent_perc_"))

    for v in inventory["videos"]:
        path = input_dir / v["file"]
        print(f"[perception] watching {v['file']} ({v['duration_sec']}s)...")
        frames = []
        if api_key:
            fd = tmp / v["file"].replace("/", "_")
            fd.mkdir(exist_ok=True, parents=True)
            frames = extract_frames(path, fd)
        info = {
            "silent_ranges": detect_silence(path),
            "scene_cut_times": detect_scene_cuts(path),
            "frames": describe_frames(frames, api_key) if api_key else [],
        }
        good = [f for f in info["frames"] if not f.get("dead_air")]
        energy = sorted([f.get("energy", 5) for f in info["frames"]], reverse=True)[:3]
        print(f"[perception] {len(info['frames'])} frames described, "
              f"{len(good)} live, {len(info['silent_ranges'])} silent ranges")
        content[v["file"]] = info

    for i in inventory["images"]:
        path = input_dir / i["file"]
        if api_key:
            desc = describe_image(path, api_key)
            if desc:
                content[i["file"]] = {"is_image": True, "desc": desc}

    out_dir = Path(os.environ.get("VIDAGENT_OUTPUT_DIR", "output"))
    out_dir.mkdir(exist_ok=True)
    out_dir.joinpath("content.json").write_text(json.dumps(content, indent=1))
    return content
