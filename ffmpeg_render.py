"""
ffmpeg render executor: translates the LLM's edit plan into ONE ffmpeg
command (a filter_complex graph) and runs it.

Aspect-ratio policy: the output size follows the MAJORITY orientation of
the source media. Clips whose orientation matches get a plain center-crop;
mismatched clips are scaled to fit and placed on a blurred, enlarged copy
of themselves (like phone-video players) — nothing is ever decapitated.
"""

import subprocess
import tempfile
from pathlib import Path

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FPS = 24
TRANS_DUR = 0.7
CUT_T = 0.04
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

XFADE = {"fade": "fade", "crossfade": "fade", "dip": "fadeblack", "cut": "fade"}


def probe_has_audio(path: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    return bool(out.stdout.strip())


def probe_size(path: Path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    try:
        w, h = out.stdout.strip().split(",")[:2]
        return int(w), int(h)
    except Exception:
        return 1280, 720


def majority_orientation(inventory) -> str:
    """'portrait' if most media is taller than wide, else 'landscape'."""
    tall = wide = 0
    for v in inventory.get("videos", []):
        w, h = map(int, v["resolution"].split("x"))
        tall += h > w
        wide += h <= w
    for i in inventory.get("images", []):
        w, h = map(int, i["resolution"].split("x"))
        tall += h > w
        wide += h <= w
    return "portrait" if tall >= wide else "landscape"


def _fit(k, iw, ih, W, H, filters, zoom_pad=False):
    """Return (label, extra filters) converting input [k:v] to W x H.
    Matching orientation -> crop. Mismatched -> blurred-background pad."""
    label = f"src{k}"
    if iw and ih and abs((iw / ih) - (W / H)) / (W / H) < 0.15:
        # same aspect family: center-crop is safe
        filters.append(
            f"[{k}:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H}[{label}]")
        return label, None
    # mismatch: scale to fit, over a blurred, stretched copy of itself
    filters.append(f"[{k}:v]split[fg{k}][bg{k}]")
    filters.append(f"[bg{k}]scale={W}:{H},gblur=sigma=40[bgb{k}]")
    filters.append(
        f"[fg{k}]scale={W}:{H}:force_original_aspect_ratio=decrease[fgs{k}]")
    filters.append(f"[bgb{k}][fgs{k}]overlay=(W-w)/2:(H-h)/2[{label}]")
    return label, None


def render(plan, inventory, W, H, input_dir, out_path="output/output.mp4"):
    source_map = {p.name: p for p in Path(input_dir).iterdir()}
    tmpdir = Path(tempfile.mkdtemp(prefix="vidagent_"))

    inputs = ["-f", "lavfi", "-t", "7200", "-i", "anullsrc=r=48000:cl=stereo"]
    SILENT = 0
    k = 1
    filters = []
    entries = []

    def add_entry(chain_tail, vchain_full, alabel, dur, transition_out):
        """vchain_full: list of filters FROM the src stream label to [v{k}]."""
        nonlocal k
        vlabel = f"v{k}"
        filters.append(vchain_full + f"[{vlabel}]")
        entries.append({"vlabel": vlabel, "alabel": alabel, "dur": dur,
                        "transition_out": transition_out})
        k += 1

    # title card
    if str(plan.get("title") or "").strip():
        tf = tmpdir / "title.txt"
        tf.write_text(str(plan["title"]))
        inputs += ["-f", "lavfi", "-t", "2.2", "-i",
                   f"color=c=0x0a0a0c:s={W}x{H}:r={FPS}"]
        add_entry(None,
                  f"[{k}:v]drawtext=fontfile={FONT}:textfile={tf}"
                  f":fontsize={int(H*0.07)}:fontcolor=white"
                  f":x=(w-text_w)/2:y=(h-text_h)/2"
                  f",fade=t=in:st=0:d=0.6,fade=t=out:st=1.6:d=0.5",
                  None, 2.2, "fade")

    for item in plan["sequence"]:
        path = source_map[item["source"]]
        is_video = path.suffix.lower() in VIDEO_EXT
        speed = float(item.get("speed", 1.0) or 1.0)
        vol = float(item.get("volume", 1.0))
        iw, ih = probe_size(path)

        if is_video:
            ss = float(item.get("start") or 0)
            dur = float(item.get("end") or (ss + 3)) - ss
            dur = max(0.4, dur)
            eff = dur / speed
            inputs += ["-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", str(path)]
            src, _ = _fit(k, iw, ih, W, H, filters)

            parts = []
            if item.get("bw"):
                parts.append("hue=s=0")
            if speed != 1.0:
                parts.append(f"setpts=PTS/{speed}")
            parts += ["setpts=PTS-STARTPTS", f"fps={FPS}", "setsar=1"]  # reset PTS, then stamp fps
            if item.get("caption"):
                cf = tmpdir / f"cap_{k}.txt"
                cf.write_text(str(item["caption"]))
                parts.append(
                    f"drawtext=fontfile={FONT}:textfile={cf}"
                    f":fontsize={int(H*0.05)}:fontcolor=white"
                    f":box=1:boxcolor=black@0.45:boxborderw=14"
                    f":x=(w-text_w)/2:y=0.86*h")
            parts.append("format=yuv420p")
            vchain = f"[{src}]" + ",".join(parts)
            alabel = None
            has_audio = probe_has_audio(path)
            if has_audio:
                alabel = f"a{k}"
                filters.append(
                    f"[{k}:a]atempo={speed},volume={vol},"
                    f"asetpts=N/SR/TB[{alabel}]")
            add_entry(None, vchain, alabel, eff, item.get("transition", "cut"))
        else:
            dur = max(0.4, float(item.get("duration") or 3))
            eff = dur

            if item.get("zoom"):
                # For zoompan we need to cap frames at the INPUT level.
                # -loop 1 with zoompan causes stalls because zoompan
                # generates exactly d frames then stops, but -loop 1 keeps
                # feeding frames downstream. Use -t to hard-limit the input
                # to exactly the frames zoompan will consume.
                frames = int(eff * FPS)
                inputs += ["-loop", "1", "-t", f"{eff:.6f}", "-r", str(FPS),
                           "-i", str(path)]
                # zoompan on a pre-sized, pre-looped image stream
                # _fit is NOT used here — zoompan does its own scale
                vchain = (
                    f"[{k}:v]"
                    f"scale={W*2}:{H*2}:force_original_aspect_ratio=increase,"
                    f"crop={W*2}:{H*2},"
                    f"zoompan=z='min(zoom+0.0012,1.22)'"
                    f":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                    f":d={frames}:s={W}x{H}:fps={FPS},"
                    f"setpts=PTS-STARTPTS,"
                    f"fps={FPS},setsar=1,format=yuv420p"
                )
                if item.get("caption"):
                    cf = tmpdir / f"cap_{k}.txt"
                    cf.write_text(str(item["caption"]))
                    vchain = vchain.replace(
                        ",setsar=1,format=yuv420p",
                        f",setsar=1,"
                        f"drawtext=fontfile={FONT}:textfile={cf}"
                        f":fontsize={int(H*0.05)}:fontcolor=white"
                        f":box=1:boxcolor=black@0.45:boxborderw=14"
                        f":x=(w-text_w)/2:y=0.86*h,format=yuv420p"
                    )
            else:
                inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(path)]
                src, _ = _fit(k, iw, ih, W, H, filters)
                parts = ["setpts=PTS-STARTPTS", f"fps={FPS}", "setsar=1"]
                if item.get("caption"):
                    cf = tmpdir / f"cap_{k}.txt"
                    cf.write_text(str(item["caption"]))
                    parts.append(
                        f"drawtext=fontfile={FONT}:textfile={cf}"
                        f":fontsize={int(H*0.05)}:fontcolor=white"
                        f":box=1:boxcolor=black@0.45:boxborderw=14"
                        f":x=(w-text_w)/2:y=0.86*h")
                parts.append("format=yuv420p")
                vchain = f"[{src}]" + ",".join(parts)

            add_entry(None, vchain, None, eff, item.get("transition", "cut"))

    # timeline math
    n = len(entries)
    Ts = [0.0]
    for i in range(1, n):
        tr = entries[i - 1]["transition_out"]
        Ts.append(CUT_T if tr == "cut" else TRANS_DUR)
    starts = [0.0]
    for i in range(1, n):
        starts.append(starts[i - 1] + entries[i - 1]["dur"] - Ts[i])
    total = starts[-1] + entries[-1]["dur"] if n else 0

    if n == 1:
        vcur = entries[0]["vlabel"]
    else:
        prev = entries[0]["vlabel"]
        for i in range(1, n):
            tr = XFADE.get(entries[i - 1]["transition_out"], "fade")
            outlbl = f"vx{i}"
            filters.append(
                f"[{prev}][{entries[i]['vlabel']}]"
                f"xfade=transition={tr}:duration={Ts[i]:.3f}"
                f":offset={starts[i]:.3f}[{outlbl}]")
            prev = outlbl
        vcur = prev
    filters.append(f"[{vcur}]fade=t=out:st={max(total-0.6, 0):.3f}:d=0.6[vout]")

    # audio — each clip's audio trimmed to its duration, delayed to its start
    amix_in = []
    for i, e in enumerate(entries):
        ms = int(round(starts[i] * 1000))
        clip_dur = e["dur"]
        if e["alabel"]:
            # real audio: trim to clip duration then delay
            filters.append(
                f"[{e['alabel']}]atrim=0:{clip_dur:.3f},asetpts=N/SR/TB,"
                f"adelay={ms}:all=1[ad{i}]")
        else:
            # silent fill: trim anullsrc to clip duration then delay
            filters.append(
                f"[{SILENT}:a]atrim=0:{clip_dur:.3f},asetpts=N/SR/TB,"
                f"adelay={ms}:all=1[ad{i}]")
        amix_in.append(f"[ad{i}]")

    if inventory.get("music"):
        mfile = Path(input_dir) / inventory["music"][0]["file"]
        inputs += ["-i", str(mfile)]
        m = sum(1 for j, a in enumerate(inputs) if a == "-i") - 1
        mv = float(plan.get("music_volume", 0.25))
        filters.append(
            f"[{m}:a]aloop=loop=-1:size=44100,atrim=0:{total:.3f},"
            f"volume={mv}[am]")
        amix_in.append("[am]")

    if len(amix_in) > 1:
        filters.append(
            f"{''.join(amix_in)}amix=inputs={len(amix_in)}:normalize=0"
            f":duration=longest,alimiter=limit=0.95,"
            f"atrim=0:{total:.3f},asetpts=N/SR/TB[aout]")
    else:
        filters.append(
            f"{amix_in[0]}atrim=0:{total:.3f},asetpts=N/SR/TB[aout]")

    # Build keyframe force list: every 2s + at every xfade transition point
    kf_times = set()
    for t_int in range(0, int(total) + 1, 2):
        kf_times.add(float(t_int))
    for s in starts:
        kf_times.add(round(s, 3))
    kf_list = ",".join(f"{t:.3f}" for t in sorted(kf_times) if t <= total)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    graph = ";".join(filters)
    import os as _os
    if _os.environ.get("DUMP_GRAPH"):
        Path("output/graph.txt").write_text("\n".join(filters))
    cmd = (["ffmpeg", "-y", "-v", "error", "-stats"] + inputs +
           ["-filter_complex", graph,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264",
            "-profile:v", "high",
            "-level:v", "4.0",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709",
            "-color_trc", "bt709",
            "-color_primaries", "bt709",
            "-preset", "medium", "-crf", "20",
            "-g", str(FPS * 2),
            "-keyint_min", str(FPS),
            "-force_key_frames", kf_list,
            "-sc_threshold", "0",
            "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
            "-r", str(FPS),
            "-t", f"{total:.3f}",
            "-movflags", "+faststart",
            str(out_path)])
    print(f"[render] {n} entries, {len(filters)} filters, {total:.1f}s target")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{proc.stderr[-3000:]}")
    return out_path
