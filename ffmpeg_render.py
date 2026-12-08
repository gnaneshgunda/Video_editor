"""
ffmpeg render executor: translates the LLM's edit plan into ONE ffmpeg
command (a filter_complex graph) and runs it. Trims, scaling, transitions
(xfade), zoom (zoompan), captions (drawtext) and audio mixing all happen
inside ffmpeg's C code, so rendering runs at native speed.
"""

import subprocess
import tempfile
from pathlib import Path

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FPS = 24
TRANS_DUR = 0.7
CUT_T = 0.04  # near-zero overlap for hard cuts
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

XFADE = {"fade": "fade", "crossfade": "fade", "dip": "fadeblack", "cut": "fade"}


def probe_has_audio(path: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    return bool(out.stdout.strip())


def render(plan, inventory, W, H, input_dir, out_path="output/output.mp4"):
    source_map = {p.name: p for p in Path(input_dir).iterdir()}
    tmpdir = Path(tempfile.mkdtemp(prefix="vidagent_"))

    # ---------------- inputs + per-entry chains ----------------
    inputs = ["-f", "lavfi", "-t", "7200", "-i", "anullsrc=r=48000:cl=stereo"]
    SILENT = 0
    k = 1  # next input index

    filters = []
    entries = []  # {vlabel, alabel|None, dur, transition_out}

    def add_entry(vchain, alabel, dur, transition_out):
        nonlocal k
        vlabel = f"v{k}"
        filters.append(f"[{k}:v]" + ",".join(vchain) + f"[{vlabel}]")
        entries.append({"vlabel": vlabel, "alabel": alabel, "dur": dur,
                        "transition_out": transition_out})
        k += 1

    # title card
    if str(plan.get("title") or "").strip():
        tf = tmpdir / "title.txt"
        tf.write_text(str(plan["title"]))
        inputs += ["-f", "lavfi", "-t", "2.2", "-i",
                   f"color=c=0x0a0a0c:s={W}x{H}:r={FPS}"]
        add_entry(
            [f"drawtext=fontfile={FONT}:textfile={tf}"
             f":fontsize={int(H*0.07)}:fontcolor=white"
             f":x=(w-text_w)/2:y=(h-text_h)/2",
             "fade=t=in:st=0:d=0.6", "fade=t=out:st=1.6:d=0.5"],
            None, 2.2, "fade")

    # media entries
    for item in plan["sequence"]:
        path = source_map[item["source"]]
        is_video = path.suffix.lower() in VIDEO_EXT
        speed = float(item.get("speed", 1.0) or 1.0)
        vol = float(item.get("volume", 1.0))
        chain = []

        if is_video:
            ss = float(item.get("start") or 0)
            dur = float(item.get("end") or (ss + 3)) - ss
            dur = max(0.4, dur)
            eff = dur / speed
            inputs += ["-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", str(path)]
            chain += [f"scale={W}:{H}:force_original_aspect_ratio=increase",
                      f"crop={W}:{H}"]
            if item.get("bw"):
                chain.append("hue=s=0")
            if speed != 1.0:
                chain.append(f"setpts=PTS/{speed}")
            chain.append(f"fps={FPS}")  # re-stamp rate after setpts
            chain.append("setsar=1")
            has_audio = probe_has_audio(path)
        else:
            dur = max(0.4, float(item.get("duration") or 3))
            eff = dur
            has_audio = False
            if item.get("zoom"):
                inputs += ["-i", str(path)]
                frames = int(eff * FPS)
                chain += [f"scale={W*2}:{H*2}",
                          f"zoompan=z='min(zoom+0.0015,1.25)'"
                          f":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                          f":d={frames}:s={W}x{H}:fps={FPS}",
                          f"fps={FPS}", "setsar=1"]
            else:
                inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(path)]
                chain += [f"scale={W}:{H}:force_original_aspect_ratio=increase",
                          f"crop={W}:{H}", f"fps={FPS}", "setsar=1"]

        if item.get("caption"):
            cf = tmpdir / f"cap_{k}.txt"
            cf.write_text(str(item["caption"]))
            chain += [f"drawtext=fontfile={FONT}:textfile={cf}"
                      f":fontsize={int(H*0.05)}:fontcolor=white"
                      f":box=1:boxcolor=black@0.45:boxborderw=14"
                      f":x=(w-text_w)/2:y=0.86*h"]

        chain.append("format=yuv420p")

        alabel = None
        if has_audio:
            alabel = f"a{k}"
            filters.append(
                f"[{k}:a]atempo={speed},volume={vol},"
                f"asetpts=N/SR/TB[{alabel}]")

        add_entry(chain, alabel, eff, item.get("transition", "cut"))

    # ---------------- timeline math ----------------
    n = len(entries)
    Ts = [0.0]  # Ts[i] = overlap between entry i-1 and i
    for i in range(1, n):
        tr = entries[i - 1]["transition_out"]
        Ts.append(CUT_T if tr == "cut" else TRANS_DUR)
    starts = [0.0]
    for i in range(1, n):
        starts.append(starts[i - 1] + entries[i - 1]["dur"] - Ts[i])
    total = starts[-1] + entries[-1]["dur"] if n else 0

    # ---------------- video: xfade chain ----------------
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

    # ---------------- audio ----------------
    amix_in = []
    for i, e in enumerate(entries):
        ms = int(round(starts[i] * 1000))
        if e["alabel"]:
            filters.append(f"[{e['alabel']}]adelay={ms}:all=1[ad{i}]")
        else:
            filters.append(
                f"[{SILENT}:a]atrim=0:{e['dur']:.3f},asetpts=N/SR/TB,"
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
            f":duration=longest,alimiter=limit=0.95[aout]")
    else:
        filters.append(f"{amix_in[0]}anull[aout]")

    # ---------------- run ----------------
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    graph = ";".join(filters)
    import os
    if os.environ.get("DUMP_GRAPH"):
        Path("output/graph.txt").write_text(
            "ffmpeg -y " + " ".join(inputs) + " -filter_complex " + graph + "\n\n"
            + graph.replace(";", ";\n"))
    cmd = (["ffmpeg", "-y", "-v", "error", "-stats"] + inputs +
           ["-filter_complex", graph,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k", "-r", str(FPS),
            "-movflags", "+faststart", str(out_path)])
    print(f"[render] {n} timeline entries, {len(filters)} filters, "
          f"target {total:.1f}s")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{proc.stderr[-3000:]}")
    return out_path
