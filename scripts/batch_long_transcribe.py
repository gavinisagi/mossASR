# -*- coding: utf-8 -*-
"""批量转录 >28min 长视频：复用 AIConference2026 流水线的 transcribe_video()
（切分+逐块转+拼接+超时重试），输出统一 schema JSON 到 mossASR/results/<子目录>/。

- 只做转录，不跑流水线的 enrichment 阶段。
- 用已提取的 .flac 作切分源（省一次视频解码）。
- 幂等：已存在的输出跳过。中间块用临时目录，跑完自动清。
- 用法: python scripts/batch_long_transcribe.py [videoId ...]
        不传 id → 跑 results/_over28min.txt 里全部 28 个。
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

_REPO = Path(__file__).resolve().parents[1]  # mossASR 仓库根
# AIConference2026 默认与本仓库并列；可用 AICONF_DIR 覆盖。
AICONF = os.environ.get("AICONF_DIR", str(_REPO.parent / "AIConference2026"))
sys.path.insert(0, AICONF)
from pipeline.transcribe import transcribe_video  # noqa: E402

DATA = Path(AICONF) / "data"
RESULTS = _REPO / "results"
LIST = RESULTS / "_over28min.txt"


def video_id_of(stem: str) -> str | None:
    m = re.findall(r"\[([A-Za-z0-9_-]{6,})\]", stem)
    return m[-1] if m else None


def main() -> int:
    only = set(sys.argv[1:])  # 可选：只跑指定 videoId（验证用）
    rels = [l.strip() for l in LIST.read_text(encoding="utf-8").splitlines() if l.strip()]

    total = len(rels)
    ok = skip = fail = 0
    failed = []
    for i, rel in enumerate(rels, 1):
        flac = DATA / rel
        vid = video_id_of(flac.stem)
        if only and vid not in only:
            continue
        if not vid:
            print(f"[{i}/{total}] SKIP 无videoId {rel}", flush=True); fail += 1; failed.append(rel); continue
        sub = Path(rel).parts[0]
        out = RESULTS / sub / f"{vid}.json"
        if out.exists() and out.stat().st_size > 0:
            print(f"[{i}/{total}] SKIP {vid}（已存在）", flush=True); skip += 1; continue
        if not flac.exists():
            print(f"[{i}/{total}] FAIL {vid} 缺flac: {flac}", flush=True); fail += 1; failed.append(vid); continue
        try:
            print(f"[{i}/{total}] 转录 {vid} ...", flush=True)
            with tempfile.TemporaryDirectory() as td:
                result = transcribe_video(vid, flac, None, Path(td), False)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            n = len(result["segments"])
            spk = sorted({s["speaker"] for s in result["segments"]})
            print(f"[{i}/{total}] OK   {vid} segs={n} scope={result['asr']['speakerScope']} spk={spk}", flush=True)
            ok += 1
        except Exception as e:
            print(f"[{i}/{total}] FAIL {vid}: {str(e)[:240]}", flush=True)
            fail += 1; failed.append(vid)

    print(f"DONE ok={ok} skip={skip} fail={fail} total={total}", flush=True)
    if failed:
        print("FAILED: " + ", ".join(failed), flush=True)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
