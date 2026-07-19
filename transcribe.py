# -*- coding: utf-8 -*-
"""MOSS-Transcribe-Diarize ASR 测试脚本。

用法:
    python transcribe.py <音频文件1> [音频文件2 ...] [--out-dir results] [--max-new-tokens 8192]

长音频会自动按 --chunk-seconds(默认 480s)分块转写再合并,
以适配 12GB 显存(整段 prefill 的注意力矩阵放不下)。
注意:说话人编号(S01/S02...)是分块内局部编号,跨块不保证一致。

对每个音频,在输出目录生成:
    <名字>.raw.txt       模型原始输出([start][Sxx]text[end] 紧凑格式,已按块偏移校正)
    <名字>.segments.txt  逐段可读文本(时间 + 说话人 + 内容)
    <名字>.json          结构化结果(原始文本 + 分段 + 耗时统计)
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from moss_transcribe_diarize import parse_transcript
from moss_transcribe_diarize.inference_utils import (
    build_transcription_messages,
    generate_transcription,
    load_audio_item,
    resolve_device,
)

MODEL_ID = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
SAMPLE_RATE = 16000


def fmt_time(seconds: float) -> str:
    h, rem = divmod(seconds, 3600.0)
    m, s = divmod(rem, 60.0)
    if h >= 1:
        return f"{int(h)}:{int(m):02d}:{s:05.2f}"
    return f"{int(m):02d}:{s:05.2f}"


def transcribe_array(model, processor, audio, device, dtype, max_new_tokens, prompt=None):
    """把一段波形写成临时 wav 后走官方推理流程。"""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        sf.write(tmp_path, audio, SAMPLE_RATE)
        if prompt:
            messages = build_transcription_messages(tmp_path, prompt=prompt)
        else:
            messages = build_transcription_messages(tmp_path)
        return generate_transcription(
            model,
            processor,
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            device=device,
            dtype=dtype,
            token_callback=lambda n: (
                print(f"[进度] 已生成 {n} tokens", flush=True) if n % 200 == 0 else None
            ),
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="MOSS-Transcribe-Diarize ASR 测试")
    parser.add_argument("audio", nargs="+", help="音频/视频文件路径")
    parser.add_argument("--out-dir", default="results", help="输出目录(默认 results)")
    parser.add_argument("--max-new-tokens", type=int, default=8192,
                        help="每块生成上限(默认 8192)")
    parser.add_argument("--chunk-seconds", type=int, default=480,
                        help="分块长度秒数,0 表示整段一次推理(默认 480)")
    parser.add_argument("--prompt", default=None, help="自定义提示词(可加热词)")
    args = parser.parse_args()

    audio_paths = [Path(p) for p in args.audio]
    missing = [p for p in audio_paths if not p.exists()]
    if missing:
        for p in missing:
            print(f"[错误] 文件不存在: {p}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device("auto")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"[信息] 设备: {device}, 精度: {dtype}")

    print(f"[信息] 加载模型 {MODEL_ID} ...")
    t0 = time.perf_counter()
    model = (
        AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype="auto")
        .to(dtype=dtype)
        .to(device)
        .eval()
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    print(f"[信息] 模型加载完成,耗时 {time.perf_counter() - t0:.1f}s")

    for audio_path in audio_paths:
        print(f"\n[信息] 转写: {audio_path}")
        waveform = load_audio_item(str(audio_path), sampling_rate=SAMPLE_RATE)
        duration = len(waveform) / SAMPLE_RATE
        print(f"[信息] 音频时长 {fmt_time(duration)}")

        chunk_len = args.chunk_seconds * SAMPLE_RATE if args.chunk_seconds > 0 else len(waveform)
        n_chunks = max(1, -(-len(waveform) // chunk_len))

        all_segments = []
        raw_parts = []
        total_tokens = 0
        t_start = time.perf_counter()

        for i in range(n_chunks):
            offset_s = i * args.chunk_seconds if args.chunk_seconds > 0 else 0.0
            chunk = waveform[i * chunk_len:(i + 1) * chunk_len]
            if n_chunks > 1:
                print(f"[信息] 块 {i + 1}/{n_chunks} "
                      f"({fmt_time(offset_s)} - {fmt_time(offset_s + len(chunk) / SAMPLE_RATE)})")
            t_chunk = time.perf_counter()
            result = transcribe_array(
                model, processor, chunk, device, dtype, args.max_new_tokens, args.prompt
            )
            total_tokens += result["generated_tokens"]
            print(f"[信息] 块耗时 {time.perf_counter() - t_chunk:.1f}s, "
                  f"生成 {result['generated_tokens']} tokens")

            for seg in parse_transcript(result["text"]):
                all_segments.append({
                    "start": round(seg.start + offset_s, 2),
                    "end": round(seg.end + offset_s, 2),
                    "speaker": seg.speaker,
                    "text": seg.text,
                    "chunk": i,
                })
                raw_parts.append(
                    f"[{seg.start + offset_s:.2f}][{seg.speaker}]{seg.text}[{seg.end + offset_s:.2f}]"
                )

        elapsed = time.perf_counter() - t_start
        print(f"[信息] 总推理耗时 {elapsed:.1f}s (RTF {elapsed / duration:.3f}), "
              f"共 {total_tokens} tokens")

        stem = audio_path.stem
        (out_dir / f"{stem}.raw.txt").write_text("".join(raw_parts), encoding="utf-8")

        lines = [
            f"[{fmt_time(s['start'])} -> {fmt_time(s['end'])}] {s['speaker']}: {s['text']}"
            for s in all_segments
        ]
        (out_dir / f"{stem}.segments.txt").write_text("\n".join(lines), encoding="utf-8")

        payload = {
            "audio": str(audio_path),
            "model": MODEL_ID,
            "duration_seconds": round(duration, 2),
            "chunk_seconds": args.chunk_seconds,
            "num_chunks": n_chunks,
            "inference_seconds": round(elapsed, 2),
            "rtf": round(elapsed / duration, 4),
            "generated_tokens": total_tokens,
            "note": "说话人编号为分块内局部编号,跨块不保证一致" if n_chunks > 1 else "",
            "segments": all_segments,
        }
        (out_dir / f"{stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        print(f"[信息] 共 {len(all_segments)} 段,说话人: "
              f"{sorted({s['speaker'] for s in all_segments})}")
        print(f"[信息] 结果已写入 {out_dir / stem}.{{raw.txt,segments.txt,json}}")
        for line in lines[:8]:
            print("  " + line)
        if len(lines) > 8:
            print(f"  ... 共 {len(lines)} 段")

    return 0


if __name__ == "__main__":
    sys.exit(main())
