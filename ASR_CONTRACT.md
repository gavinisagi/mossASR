# ASR 契约交接（producer 侧任务入口）

本目录（mossASR）作为 **AIConference2026 视频清洗流水线的 ASR provider**。你的任务：把现有转写能力封装成一个满足统一契约的 CLI，并本地部署好让流水线直接调用。

## 权威契约（在 AIConference2026 仓库，勿在本处另立一份）

- 人读契约：`../AIConference2026/pipeline/contracts/moss-asr-contract.md`
- 机器 schema：`../AIConference2026/pipeline/contracts/moss_asr_result.schema.json`

**先完整读这两份**，它们定义了输入、输出 JSON 形状、边界划分（长视频切分归流水线、不归你）、验收标准。

## 你要交付的东西（摘要，细节以权威契约为准）

1. `mossASR/scripts/moss_transcribe.py`（或等价 CLI）：
   `python moss_transcribe.py <INPUT> --out <OUT.json> [--video-id ID] [--prompt "热词"]`
   - 输入一个 ≤28min 音频/视频文件 → 写出一份满足 schema 的统一 JSON。
   - 服务未起时自动 `start_server.ps1` 拉起；成功退出 0，失败非 0。
   - 你现有 `asr_client.py` 已完成 90%，改造点：按 schema 补 `schemaVersion/source/asr` 字段、给 `segments` 加 `seg_00001` 形式 id、输出单文件到 `--out`、退出码语义。
2. 对 `results/` 已有两场样本重跑，产出通过 schema 校验（契约 §6 的 4 条验收）。
3. 服务保持可 `start_server.ps1` 拉起、`/health` 200。

完成后流水线侧 `pipeline/providers/moss.py` 即插即用，无需你再改。
