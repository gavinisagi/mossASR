# -*- coding: utf-8 -*-
"""统一 ASR CLI：把 MOSS-Transcribe-Diarize 转写封装成满足统一契约的单文件命令。

契约（权威）：
  ../AIConference2026/pipeline/contracts/moss-asr-contract.md
  ../AIConference2026/pipeline/contracts/moss_asr_result.schema.json

用法：
    <venv-python> scripts\\moss_transcribe.py <INPUT> --out <OUT.json> \\
        [--video-id ID] [--prompt "热词提示"]

行为：
  - 输入一个 ≤28min 的音频/视频文件（长视频切分由流水线负责，不在此）。
  - 服务未起时自动 start_server.ps1 拉起；起不来则非零退出并报错。
  - 转写后写出一份满足 moss_asr_result.schema.json 的统一 JSON 到 --out。
  - 成功退出码 0，失败非 0（失败不留半成品 out）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# CJK 不得乱码：统一 UTF-8 输出
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import requests

from moss_transcribe_diarize import parse_transcript

# 一律用 127.0.0.1：WSL 端口转发不监听 IPv6 的 ::1，用 localhost 会超时
SERVER = "http://127.0.0.1:8000"
MODEL_ID = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
BACKEND = "vLLM (WSL2)"
PROVIDER = "moss-asr"
VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".flv", ".wmv"}
# 服务端 --max-model-len 40960：单次可整段处理约 30 分钟（契约边界 ≤28min）
MAX_SINGLE_PASS_SECONDS = 28 * 60  # 契约单次上限；超过应由流水线切分后逐块调用，不在此静默截断
# yt-dlp 文件名末尾 [VIDEOID] 约定（与 catalog video_id 对齐）；取最后一个匹配
_VIDEO_ID_RE = re.compile(r"\[([A-Za-z0-9_-]{6,})\]")

_SCRIPT_DIR = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def wsl_path(win_path: Path) -> str:
    p = str(win_path.resolve())
    drive = p[0].lower()
    return f"/mnt/{drive}" + p[2:].replace("\\", "/")


def parse_video_id(path: Path) -> str | None:
    """从文件名末尾 [VIDEOID] 解析 video_id；取最后一个匹配。"""
    m = _VIDEO_ID_RE.findall(path.stem)
    return m[-1] if m else None


def ensure_service() -> None:
    """健康探测；未起则调 start_server.ps1 幂等拉起。失败抛异常。"""
    try:
        requests.get(f"{SERVER}/health", timeout=2).raise_for_status()
        return
    except Exception:
        pass

    log("[信息] 服务未运行，尝试 start_server.ps1 拉起（首次冷启约 2-3min）...")
    ps1 = _SCRIPT_DIR / "start_server.ps1"
    if not ps1.exists():
        raise RuntimeError(f"服务未运行且找不到启动脚本：{ps1}")
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
         "-File", str(ps1)],
        capture_output=True, text=True, encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"start_server.ps1 失败（exit {proc.returncode}）：\n"
            f"{(proc.stdout or '')[-500:]}\n{(proc.stderr or '')[-500:]}"
        )
    # 再确认一次健康
    try:
        requests.get(f"{SERVER}/health", timeout=5).raise_for_status()
    except Exception as e:
        raise RuntimeError(f"start_server.ps1 返回成功但 /health 仍不可达：{e}")


def extract_audio(src: Path) -> Path:
    """视频/超大文件：用 WSL 的 ffmpeg 提取 16kHz 单声道 FLAC。"""
    dst = Path(tempfile.gettempdir()) / f"{src.stem}_16k.flac"
    log(f"[信息] 提取音频: {src.name} -> {dst.name}")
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


def detect_language(segments: list) -> str:
    """粗判主语言：CJK 字符占比高 → zh，否则 en（对齐 adapter._detect_language）。"""
    text = " ".join((s.text or "") for s in segments[:50])
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    return "zh" if cjk > max(10, len(text) * 0.1) else "en"


def transcribe(path: Path, prompt: str | None) -> dict:
    """转写单文件 → 满足统一 schema 的 dict。"""
    src = path
    if path.suffix.lower() in VIDEO_EXTS or path.stat().st_size > 190 * 1024 * 1024:
        src = extract_audio(path)

    duration = audio_duration_seconds(src)
    if duration <= 0:
        raise RuntimeError(f"无法获取音频时长（时长 <= 0）：{path}")
    if duration > MAX_SINGLE_PASS_SECONDS:
        raise RuntimeError(
            f"音频时长 {fmt_time(duration)} 超过单次上限 {fmt_time(MAX_SINGLE_PASS_SECONDS)}"
            f"（契约：>28min 应由流水线切分后逐块调用，不在此静默截断）。"
            f"请改用 AIConference2026 流水线处理此视频（自动切分+拼接）。")
    # 输出预算：约 9 token/秒，留 30% 余量，封顶 20000
    max_tokens = min(20000, int(duration * 9 * 1.3) + 500)

    log(f"[信息] 转写: {path.name}（时长 {fmt_time(duration)}）")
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
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")

    text = resp.json()["text"]
    segs = parse_transcript(text)

    # seg id 零填充 5 位、按 start 升序、单次调用内唯一
    ordered = sorted(segs, key=lambda s: (s.start, s.end))
    segments = [
        {
            "id": f"seg_{i + 1:05d}",
            "start": float(s.start),
            "end": float(s.end),
            "speaker": s.speaker,
            "text": s.text or "",
            "avgLogprob": None,
        }
        for i, s in enumerate(ordered)
    ]

    result = {
        "schemaVersion": 1,
        "source": {
            "videoId": None,  # 由 main 填入（已校验解析成功）
            "inputPath": str(path.resolve()),
            "mediaSha256": None,
            "durationSeconds": round(duration, 2),
        },
        "asr": {
            "provider": PROVIDER,
            "model": MODEL_ID,
            "backend": BACKEND,
            "language": detect_language(ordered),
            "speakerScope": "global",
            "createdAt": None,
            "inferenceSeconds": round(elapsed, 2),
            "rtf": round(elapsed / duration, 4) if duration else None,
        },
        "segments": segments,
    }
    rtf = f", RTF {elapsed / duration:.3f}" if duration else ""
    log(f"[完成] 耗时 {elapsed:.1f}s{rtf} | {len(segments)} 段 | "
        f"说话人 {sorted({s['speaker'] for s in segments})}")
    return result


def _merge_optvals(argv: list[str], opts: set[str]) -> list[str]:
    """把分离的 `--opt value` 合并成 `--opt=value`，避免以 '-' 开头的值
    (如 YouTube id `-CnA2lGfymY`) 被 argparse 误判为另一个选项。
    对 shell 传参和 list 形式 subprocess(流水线 moss.py) 均生效；
    已是 `--opt=value` 形式的原样保留。"""
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in opts and i + 1 < len(argv):
            out.append(f"{tok}={argv[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="MOSS 统一 ASR CLI（vLLM 服务）")
    ap.add_argument("input", help="音频/视频文件路径（≤28min 单文件）")
    ap.add_argument("--out", required=True, help="产出统一 JSON 的目标路径")
    ap.add_argument("--video-id", default=None, help="YouTube video_id；不传则从文件名 [ID] 解析")
    ap.add_argument("--prompt", default=None, help="可选热词提示")
    args = ap.parse_args(_merge_optvals(sys.argv[1:], {"--video-id", "--prompt"}))

    path = Path(args.input)
    if not path.exists():
        log(f"[错误] 文件不存在: {path}")
        return 1

    # video_id：优先 --video-id，否则文件名末尾 [ID] 解析；解析不到则失败，绝不编造
    video_id = args.video_id or parse_video_id(path)
    if not video_id:
        log(f"[错误] 无法解析 videoId：文件名 {path.name} 末尾无 [VIDEOID]，"
            f"且未传 --video-id。请显式指定 --video-id。")
        return 1

    try:
        ensure_service()
        result = transcribe(path, args.prompt)
    except Exception as e:
        log(f"[错误] {e}")
        return 1

    result["source"]["videoId"] = video_id

    # 原子写出：先写临时文件再替换，失败不留半成品 out
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, out)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        log(f"[错误] 写出失败: {e}")
        return 1

    log(f"[输出] {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
