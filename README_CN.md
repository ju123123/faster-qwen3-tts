# Faster Qwen3-TTS（中文说明）

[English](README.md) | [中文](README_CN.md)

基于 CUDA Graph 捕获的 Qwen3-TTS 实时推理实现。无需依赖 Flash Attention / vLLM / Triton，核心加速来自 `torch.cuda.CUDAGraph`。同时支持流式（Streaming）与非流式（一次性）音频生成。

## 特性

- 实时/超实时推理：通过 CUDA Graph 录制并重放解码 step，显著降低 Python 调度开销
- Streaming：生成过程中持续产出可播放的音频 chunk，并提供 TTFA/RTF 等性能指标
- 多种模式：Voice Clone（参考音频）、CustomVoice（内置说话人）、VoiceDesign（指令式音色设计）
- 提供 CLI、最小化 Web Demo、OpenAI 兼容 API Server 示例

## 环境要求

- Python 3.10+
- PyTorch 2.5.1+（本项目 fast path 的 CUDA Graph 捕获在 `torch<=2.5.0` 上可能不稳定）
- NVIDIA GPU + CUDA

**Blackwell（RTX 50xx）提示：** 需要 CUDA 12.8 的 PyTorch wheel（PyTorch 2.7+）。如果默认安装不工作，请改装 `cu128` 对应版本。

## 安装

```bash
pip install faster-qwen3-tts
```

## 快速开始

### Python（推荐）

```python
from examples.audio import StreamPlayer  # 本仓库 examples/ 中的辅助类
from faster_qwen3_tts import FasterQwen3TTS

model = FasterQwen3TTS.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base")

ref_audio = "ref_audio.wav"
ref_text = (
    "I'm confused why some people have super short timelines, yet at the same time are bullish on scaling up "
    "reinforcement learning atop LLMs. If we're actually close to a human-like learner, then this whole approach "
    "of training on verifiable outcomes is doomed."
)

# 流式：边生成边返回音频 chunk
play = StreamPlayer()
try:
    for audio_chunk, sr, timing in model.generate_voice_clone_streaming(
        text="What do you mean that I'm not real?",
        language="English",
        ref_audio=ref_audio,
        ref_text=ref_text,
        chunk_size=8,  # 8 step ≈ 667ms 音频/块（取决于模型 codec）
    ):
        play(audio_chunk, sr)
finally:
    play.close()

# 非流式：一次性返回完整音频
audio_list, sr = model.generate_voice_clone(
    text="Hello world!",
    language="English",
    ref_audio=ref_audio,
    ref_text=ref_text,
)
```

本地扬声器播放（从仓库运行 examples 时）：

```bash
pip install sounddevice
```

`examples/audio.py` 中的 `StreamPlayer` 会保持一个持续的音频输出流，并把 chunk 推入队列。对于流式播放，它通常比每次 `sounddevice.play(audio_chunk, sr)` 都重建播放流更平滑。

### CLI

Voice Clone（参考音频克隆）：

```bash
faster-qwen3-tts clone \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --text "What do you mean that I'm not real?" \
  --language English \
  --ref-audio ref_audio.wav \
  --ref-text "I'm confused why some people have super short timelines, yet at the same time are bullish on scaling up reinforcement learning atop LLMs. If we're actually close to a human-like learner, then this whole approach of training on verifiable outcomes is doomed." \
  --output out.wav
```

CustomVoice（内置 speaker ID）：

```bash
faster-qwen3-tts custom --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --list-speakers
faster-qwen3-tts custom \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --speaker aiden \
  --text "What do you mean that I'm not real?" \
  --language English \
  --output out.wav
```

VoiceDesign（指令式音色设计）：

```bash
faster-qwen3-tts design \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --instruct "Warm, confident narrator with slight British accent" \
  --text "Welcome to the show." \
  --language English \
  --output out.wav
```

Streaming 直接写入最终 WAV（写入后会打印 RTF）：

```bash
faster-qwen3-tts custom \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --speaker aiden \
  --text "What do you mean that I'm not real?" \
  --language English \
  --output out.wav \
  --streaming
```

Server 模式（模型常驻内存；输入每行文本；输入 `exit` 退出）：

```bash
faster-qwen3-tts serve \
  --mode custom \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --speaker aiden \
  --language English \
  --streaming
```

更多参数请查看：

```bash
faster-qwen3-tts --help
faster-qwen3-tts clone --help
```

### Demo UI（Web）

一个最小化 Web UI：实时音频流 + TTFA/RTF 展示 + voice clone（上传 WAV 或麦克风）+ voice design（1.7B-VoiceDesign）+ streaming/non-streaming 切换 + chunk_size 调整 + WAV 下载。

```bash
pip install -e ".[demo]"
python demo/server.py
# open http://localhost:7860
```

也可以用 wheel 方式安装 demo 依赖：

```bash
pip install "faster-qwen3-tts[demo]"
python demo/server.py
```

Demo 相关细节见 [demo/README.md](demo/README.md)。

### OpenAI 兼容 API Server

`examples/openai_server.py` 暴露 `POST /v1/audio/speech`，遵循 OpenAI TTS API 的请求/响应约定，可直接接入 OpenWebUI、llama-swap 等 OpenAI-compatible 客户端。

```bash
pip install "faster-qwen3-tts[demo]"
python examples/openai_server.py \
    --ref-audio ref_audio.wav \
    --ref-text "I'm confused why some people have super short timelines, yet at the same time are bullish on scaling up reinforcement learning atop LLMs. If we're actually close to a human-like learner, then this whole approach of training on verifiable outcomes is doomed." \
    --language English --port 8000
```

```bash
curl http://localhost:8000/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"model": "tts-1", "input": "Hello world.", "voice": "alloy", "response_format": "wav"}' \
    --output speech.wav
```

如果要同时暴露多个 voice，可以传入一个 JSON 文件，把名称映射到 reference audio 配置（`--voices voices.json`）。WAV/PCM 会边生成边 stream；MP3 需要 `pydub`。

## 参数速查（常用）

- `chunk_size`（Streaming）：越小 TTFA 越低，但解码开销更频繁；越大吞吐更高但首包更慢
- `xvec_only`（Voice Clone）：`True` 为仅用 speaker embedding（更短 prefill、更干净的语言切换、通常不需要 `ref_text`）；`False` 为 ICL（需要 `ref_text` 且可能在开头出现“续音”类伪影，但质量通常更贴近参考）
- `non_streaming_mode`：这是上游 Qwen3TTS 的“文本输入策略”开关，和这里的“音频输出 streaming”是两个维度

## 常见问题（Troubleshooting）

### 1) 提示 CUDA 不可用 / 推理很慢

- 确认 `nvidia-smi` 可用、驱动正常
- 确认 PyTorch 是 CUDA 版本：`python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
- RTX 50xx / Blackwell：优先安装 `cu128` PyTorch wheel（PyTorch 2.7+）

### 2) Streaming 播放“断断续续”

Streaming 的关键是“生成与播放并行”。如果每个 chunk 都阻塞等待播放结束，会影响下一块的生成与排队。

- 本地播放建议用 `examples/audio.py` 的 `StreamPlayer` 这类“持久在线程 + 队列”方案
- chunk_size 过小可能导致 decode/播放线程切换更频繁，可尝试增大（如 8 或 12）

### 3) Voice Clone 的质量问题（口音串音、开头伪影）

- ICL 模式（`xvec_only=False`）对 `ref_text` 的准确性更敏感；尽量让 `ref_text` 与参考音频内容一致
- 参考音频末尾若不是静音，ICL 可能把“末尾音素”带到生成开头；本项目默认会给参考音频追加短静音来缓解（可参考英文 README 中 “ICL Phoneme Artifact” 部分）
- 对于多语言切换需求，优先尝试 `xvec_only=True`

## 从源码运行（基准/开发/复现）

### Linux / macOS / WSL

基准与复现实验通常从源码运行。需要安装 [uv](https://docs.astral.sh/uv/)：

```bash
git clone https://github.com/andimarafioti/faster-qwen3-tts
cd faster-qwen3-tts
./setup.sh
./benchmark.sh         # 或 ./benchmark.sh 0.6B / ./benchmark.sh 1.7B
```

基准结果会保存为 `bench_results_<GPU_NAME>.json`，并生成示例音频 `sample_0.6B.wav` / `sample_1.7B.wav`。

`setup.sh` 会尝试安装 `flash-attn`（可选项）。本项目的核心加速不依赖 flash-attn；如果安装失败属于正常情况。

### Windows（Native）

请参考 [WINDOWS_SETUP_GUIDE.md](WINDOWS_SETUP_GUIDE.md)：

```cmd
setup_windows.bat
benchmark_windows.bat
```

## 目录结构（快速导航）

- `faster_qwen3_tts/`：核心库（API、CUDA graph、streaming 实现）
- `examples/`：示例脚本（包含 OpenAI-compatible server）
- `demo/`：Web Demo（FastAPI + 前端）
- `benchmarks/`：基准相关脚本
- `tests/`：一致性与端到端测试
- `samples/`：质量对比与 parity 样例说明

## 许可证

MIT，详见 [LICENSE](LICENSE)。

## 致谢

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
- [Qwen3-TTS-streaming](https://github.com/dffdeeq/Qwen3-TTS-streaming)
- [nano-qwen3tts-vllm](https://github.com/tsdocode/nano-qwen3tts-vllm)

