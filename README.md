# mossASR — MOSS-Transcribe-Diarize 本地转写环境

基于 [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)(0.9B)的语音转写 + 说话人分离环境。推理服务跑在 WSL2 + vLLM 上(Windows 原生缺少 FlashAttention,长音频跑不动;WSL2 下 27 分钟音频约 3.3 分钟出结果,RTF ≈ 0.12)。

## 快速开始

```bat
asr.cmd 你的音频.wav
asr.cmd 会议录音.mp3 访谈.mp4
```

就这一步。脚本会自动:启动服务(已在运行则跳过)→ 视频自动提取音轨 → 转写 → 结果写入 `results\`。

每个文件输出三份结果:

| 文件 | 内容 |
|---|---|
| `results\<名字>.segments.txt` | 逐段可读文本:`[00:06.05 -> 00:09.11] S02: 说话内容` |
| `results\<名字>.json` | 结构化分段(start/end/speaker/text)+ 耗时统计 |
| `results\<名字>.raw.txt` | 模型原始输出 `[起始][Sxx]文本[结束]` |

`S01`/`S02`... 是说话人编号,整段音频内全局一致。

### 常用变体

```bat
:: 指定输出目录
MOSS-Transcribe-Diarize\.venv\Scripts\python.exe scripts\asr_client.py 音频.wav --out-dir 我的结果

:: 加热词(提高专有名词识别率)
MOSS-Transcribe-Diarize\.venv\Scripts\python.exe scripts\asr_client.py 音频.wav --prompt "请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。热词提示：Cursor, vLLM, 转写"

:: 用完停掉服务释放显存(服务空闲时占约 7GB 显存)
stop.cmd
```

## 目录结构

```
mossASR\
├── asr.cmd                  一键转写入口(起服务 + 转写)
├── stop.cmd                 停止服务
├── scripts\
│   ├── start_server.ps1     启动/检测 vLLM 服务(幂等)
│   ├── stop_server.ps1      停止服务
│   └── asr_client.py        转写客户端(上传、解析、写结果)
├── transcribe.py            备用:Windows 原生 transformers 分块方案(慢,应急用)
├── MOSS-Transcribe-Diarize\ 官方仓库 + Windows 侧 venv(客户端解析用)
├── test_data\               测试音频
└── results\                 转写结果输出
```

WSL2 侧(Ubuntu-24.04 发行版):

```
/opt/moss/serve.sh           vLLM 服务启动脚本(所有环境变量和参数都固化在这里)
/opt/moss/venv               vLLM 环境(0.23 nightly cu130 + torch 2.11)
/opt/moss/vllm.log           服务日志
/root/.cache/huggingface     模型权重(放 WSL 内是有意的,跨 /mnt/c 读会慢 10 倍)
```

## 服务说明

- 接口:OpenAI 兼容 `http://127.0.0.1:8000/v1/audio/transcriptions`(POST multipart,参数 `model` / `file` / `response_format=json` / `max_completion_tokens`)
- 一律用 `127.0.0.1` 而不是 `localhost`:部分进程里 localhost 会解析到 IPv6 的 `::1`,而 WSL 端口转发只监听 IPv4,请求会超时
- 首次启动约 2-3 分钟(编译 CUDA graph),之后请求即到即处理
- 单次整段处理上限约 **30 分钟音频**(受 12GB 显存下 `--max-model-len 40960` 限制,输入约 12.5 token/秒 + 输出约 9 token/秒)。更长音频需切分,或在更大显存的机器上调大该参数
- 音频语言 50+ 种,wav/mp3/flac/mp4 等常见格式都可以(视频和超大文件客户端会自动转 16kHz FLAC)

## 故障排查

| 现象 | 处理 |
|---|---|
| 服务起不来 / 想看日志 | `wsl -d Ubuntu-24.04 --user root -- tail -50 /opt/moss/vllm.log` |
| 报 KV cache / 显存不足 | Windows 侧有大程序占显存,关掉后重试;或把 `/opt/moss/serve.sh` 里 `--gpu-memory-utilization` 从 0.60 往下调 |
| 转写在中途截断 | `max_completion_tokens` 不够(客户端已按时长自动计算,一般不会遇到) |
| WSL 整体异常 | `wsl --shutdown` 后重新 `asr.cmd`(注意会关掉所有 WSL 发行版) |
| 服务显存不释放 | `stop.cmd`,必要时 `wsl --shutdown` |

### WSL2 特有配置(已固化在 /opt/moss/serve.sh,改动前先了解)

- `VLLM_WSL2_ENABLE_PIN_MEMORY=1`:WSL2 下 vLLM 默认禁用 pinned memory,会报 `UVA is not available`;新内核(≥6.x)实测可用,必须开
- `VLLM_USE_FLASHINFER_SAMPLER=0`:FlashInfer 采样器需要 nvcc JIT 编译,贪心解码用不到,关掉省去装 CUDA toolkit
- `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=200` / `VLLM_MAX_AUDIO_DECODE_DURATION_S=5400`:默认 25MB/600s 太小
- `--max-num-batched-tokens 24576`:vLLM 的多模态 encoder cache 等于这个值,必须大于音频 token 数(27 分钟 ≈ 20257),否则报 `exceeds the pre-allocated encoder cache size`
- 系统依赖:`build-essential` + `python3.12-dev`(Triton JIT 编译需要)

## 性能参考(RTX 4080 Laptop 12GB)

| 方案 | 27 分钟音频 | RTF | 说话人编号 |
|---|---|---|---|
| Windows transformers(`transcribe.py`) | 21.7 分钟,需分 4 块 | 0.80 | 块内局部 |
| WSL2 vLLM(本方案) | **3.3 分钟,整段** | **0.12** | **全局一致** |
