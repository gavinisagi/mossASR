# -*- coding: utf-8 -*-
"""MOSS-Transcribe-Diarize 转写客户端(调用 WSL2 里的 vLLM 服务)。

用法:
    python asr_client.py <音频文件1> [音频文件2 ...] [--out-dir results] [--prompt "热词提示..."]

对每个音频,在输出目录生成:
    <名字>.raw.txt       模型原始输出([start][Sxx]text[end] 紧凑格式)
    <名字>.segments.txt  逐段可读文本(时间 + 说话人 + 内容)
    <名字>.json          结构化结果(分段 + 耗时统计)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import requests

from moss_transcribe_diarize import parse_transcript

SERVER = "http://127.0.0.1:8000"  # 用 127.0.0.1 而非 localhost:WSL 端口转发不监听 IPv6 的 ::1
MODEL_ID = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".flv", ".wmv"}
# 服务端 --max-model-len 40960:输入约 12.5 token/秒 + 输出约 9 token/秒,
# 单次可整段处理约 30 分钟;更长的音频请先切分或调大服务端配置(见 README)
MAX_SINGLE_PASS_SECONDS = 30 * 60


def wsl_path(win_path: Path) -> str:
    p = str(win_path.resolve())
    drive = p[0].lower()
    return f"/mnt/{drive}" + p[2:].replace("\\", "/")


def extract_audio(src: Path) -> Path:
    """视频/超大文件:用 WSL 的 ffmpeg 提取 16kHz 单声道 FLAC。"""
    dst = Path(tempfile.gettempdir()) / f"{src.stem}_16k.flac"
    print(f"[信息] 提取音频: {src.name} -> {dst.name}")
    subprocess.run(
        ["wsl.exe", "-d", "Ubuntu-24.04", "--user", "root", "--",
         "ffmpeg", "-y", "-loglevel", "error", "-i", wsl_path(src),
         "-ac", "1", "-ar", "16000", "-c:a", "flac", wsl_path(dst)],
        check=True,
    )
    return dst


def audio_duration_seconds(path: Path) -> float:
    import av
    with av.open(str(path)) as c:
        if c.duration is not None:
            return c.duration / 1_000_000
    return 0.0


def fmt_time(seconds: float) -> str:
    h, rem = divmod(seconds, 3600.0)
    m, s = divmod(rem, 60.0)
    if h >= 1:
        return f"{int(h)}:{int(m):02d}:{s:05.2f}"
    return f"{int(m):02d}:{s:05.2f}"


def transcribe(path: Path, prompt: str | None, out_dir: Path) -> None:
    src = path
    if path.suffix.lower() in VIDEO_EXTS or path.stat().st_size > 190 * 1024 * 1024:
        src = extract_audio(path)

    duration = audio_duration_seconds(src)
    if duration > MAX_SINGLE_PASS_SECONDS:
        print(f"[警告] 音频 {fmt_time(duration)} 超过单次处理上限约 30 分钟,"
              f"可能因上下文不足失败。建议先切分。")
    # 输出预算:约 9 token/秒,留 30% 余量,封顶 20000
    max_tokens = min(20000, int(duration * 9 * 1.3) + 500)

    print(f"[信息] 转写: {path.name}(时长 {fmt_time(duration)})")
    data = {
        "model": MODEL_ID,
        "response_format": "json",
        "max_completion_tokens": str(max_tokens),
    }
    if prompt:
        data["prompt"] = prompt

    t0 = time.perf_counter()
    with open(src, "rb") as f:
        resp = requests.post(
            f"{SERVER}/v1/audio/transcriptions",
            data=data,
            files={"file": (src.name, f)},
            timeout=3600,
        )
    elapsed = time.perf_counter() - t0
    if resp.status_code != 200:
        print(f"[错误] HTTP {resp.status_code}: {resp.text[:300]}", file=sys.stderr)
        raise SystemExit(1)

    text = resp.json()["text"]
    segs = parse_transcript(text)

    stem = path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}.raw.txt").write_text(text, encoding="utf-8")

    lines = [
        f"[{fmt_time(s.start)} -> {fmt_time(s.end)}] {s.speaker}: {s.text}"
        for s in segs
    ]
    (out_dir / f"{stem}.segments.txt").write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "audio": str(path),
        "model": MODEL_ID,
        "backend": "vLLM (WSL2)",
        "duration_seconds": round(duration, 2),
        "inference_seconds": round(elapsed, 2),
        "rtf": round(elapsed / duration, 4) if duration else None,
        "segments": [
            {"start": s.start, "end": s.end, "speaker": s.speaker, "text": s.text}
            for s in segs
        ],
    }
    (out_dir / f"{stem}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rtf = f", RTF {elapsed / duration:.3f}" if duration else ""
    print(f"[完成] 耗时 {elapsed:.1f}s{rtf} | {len(segs)} 段 | "
          f"说话人 {sorted({s.speaker for s in segs})}")
    print(f"[输出] {out_dir / stem}.{{segments.txt,json,raw.txt}}")
    for line in lines[:5]:
        print("  " + line)
    if len(lines) > 5:
        print(f"  ... 共 {len(lines)} 段")


def main() -> int:
    ap = argparse.ArgumentParser(description="MOSS ASR 客户端(vLLM 服务)")
    ap.add_argument("audio", nargs="+", help="音频/视频文件路径")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--prompt", default=None, help="自定义提示词,可加热词")
    args = ap.parse_args()

    try:
        requests.get(f"{SERVER}/health", timeout=2).raise_for_status()
    except Exception:
        print("[错误] 服务未运行,请先执行 scripts\\start_server.ps1", file=sys.stderr)
        return 1

    for p in args.audio:
        path = Path(p)
        if not path.exists():
            print(f"[错误] 文件不存在: {path}", file=sys.stderr)
            return 1
        transcribe(path, args.prompt, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
