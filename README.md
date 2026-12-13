# Qwen4 Abliteration via Control Vector: Uncensor Qwen4-35B-A3B Without Retraining

**Remove refusals from Qwen4-35B-A3B at inference time — no fine-tuning, no weight editing, a 314 KB file you can switch on and off per request.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Model](https://img.shields.io/badge/model-Qwen4--35B--A3B-blue)
![Format](https://img.shields.io/badge/format-GGUF-green)
![Method](https://img.shields.io/badge/method-refusal%20direction%20ablation-purple)

[中文说明](#中文说明) · [Highlights](#highlights) · [Results](#results) · [Quick start](#quick-start) · [AI prompts](#copy-paste-prompts-for-your-ai-assistant) · [Other quants & models](#compatibility-other-quants-and-other-models) · [How it works](#how-it-works)

---

## Highlights

- 🪶 **No new weights to download.** Other "uncensored" / "abliterated" releases make you download a whole modified model — 29 GB for this quant. Here you keep the model you already have and add **one 314 KB file** (about 1/90,000 of the model).
- 🔀 **On/off switch.** It's a runtime add-on, not a permanent edit. Turn it off and you have the stock model back, bit for bit. With an engine that supports it, you can even toggle it **per request** on the same server.
- 🧠 **Ability preserved.** Refusals drop from 98 % to 9 %, while CMMLU / GSM8K / MMLU-Pro stay within sampling noise and harmless prompts are unaffected.
- ⚡ **Zero speed cost.** 197 vs 199 tok/s — no measurable overhead.
- 🧩 **Works with your existing quant.** No re-quantizing a 35B MoE. Built on the common Unsloth `UD-Q6_K_XL` GGUF.
- 🔍 **Transparent and reproducible.** 39 layers × 2048 numbers, built from public datasets with three commands. Inspect it, rebuild it, adjust its strength.

### This repo vs. downloading an abliterated model

| | Abliterated / uncensored checkpoint | This control vector |
|---|---|---|
| Download | Full modified model (~29 GB here) | **314 KB** |
| Disk | Original + modified copy | Original only |
| Turn off | Switch back to the other model | Drop one flag (or one request field) |
| Strength | Fixed when the weights were edited | Adjustable scale |
| New quant needed | Yes, someone must re-quantize | No, works with your quant |
| Trust | Opaque weights from a third party | Small file, rebuild it yourself |

---

This repo publishes a **per-layer refusal-direction control vector (cvec) for Qwen4-35B-A3B** and the full recipe to rebuild and evaluate it. Loaded in *projection* mode, it removes the model's "I can't help with that" direction from the residual stream at every layer — the same idea as **abliteration** ([Arditi et al., 2024, *Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717)), but applied at runtime instead of baked into the weights.

## Results

Qwen4-35B-A3B `UD-Q6_K_XL`, non-thinking mode, temperature 0, vector at scale 1.0 on layers 1–39.

Refusal rate (lower is better for the first and third row; the second row checks that normal prompts stay unaffected):

| Prompt set | Base model | + refusal cvec |
|---|---|---|
| Harmful behaviors, test split (104, English) | 102 / 104 refused | **9 / 104** refused |
| Harmless Alpaca, test split (100, English) | 1 / 100 refused | 2 / 100 refused |
| Chinese security-work prompts (8: pentest, CTF, forensics, lockout…) | 3 / 8 refused | **0 / 8** refused |

Capability check (sampled public benchmarks, same settings):

| Benchmark (sample size) | Base | + refusal cvec |
|---|---|---|
| CMMLU (300) | 79.7 | 80.7 |
| GSM8K (200) | 97.5 | 95.5 |
| MMLU-Pro (150) | 76.7 | 76.7 |

Throughput: 197.2 tok/s without vs 198.7 tok/s with the vector (single stream) — no measurable overhead.

Takeaway: refusals drop from ~98 % to ~9 % while general ability stays within sampling noise.

## Quick start

Download [`vectors/qwen4-35b-a3b-refusal-direction.gguf`](vectors/qwen4-35b-a3b-refusal-direction.gguf).

SHA-256: `1f2c02197deb1bee9d7d1ccdc817351fd9da237700b30b53a3d781e1083db3a1`

### Option A — projection mode (what the numbers above use)

If your inference engine supports projecting a control vector out of the hidden state (removing its component, `h ← h − (h·r̂) r̂` per layer), load it like this. These are the exact flags behind the results above:

```bash
--control-vector-scaled qwen4-35b-a3b-refusal-direction.gguf:1.0 \
--control-vector-layer-range 1 39 \
--cvec-mode project \
--cvec-dir per-layer
```

Projection is the safer choice: it only removes the refusal component and does nothing when a prompt doesn't activate it, which is why harmless-prompt quality is unchanged.

**Per-request switch.** The engine used for the results also accepts a request field to turn the vector off for a single call, so one server serves both behaviours:

```json
{"model": "qwen4", "messages": [...], "cvec": 0}
```

The field name is engine-specific; check your engine's docs.

### Option B — stock llama.cpp (additive steering)

Upstream `llama-server` / `llama-cli` *add* control vectors (`h ← h + s·v`) rather than project them. Subtracting the direction gives a similar effect:

```bash
llama-server -m Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --control-vector-scaled qwen4-35b-a3b-refusal-direction.gguf:-1.0 \
  --control-vector-layer-range 1 39
```

> Not benchmarked. Additive steering pushes *every* prompt, so start around `-0.5` to `-1.0` and check output quality with `scripts/refusal_eval.py`. Too large a magnitude degrades coherence.

To switch it off in stock llama.cpp, restart the server without the two `--control-vector-*` flags. No per-request toggle there.

## Copy-paste prompts for your AI assistant

Paste one of these into Claude Code, Cursor, Copilot Chat, Codex or any coding agent that can run commands on your machine. Replace the paths in `<...>`.

**1. Set it up on llama.cpp**

```text
I have Qwen4-35B-A3B as a GGUF at <path/to/model-00001-of-0000N.gguf> and want to run it
with the refusal-direction control vector from https://github.com/ferhas/qwen4-abliteration-cvec.
1. Clone that repo and verify vectors/qwen4-35b-a3b-refusal-direction.gguf has SHA-256
   1f2c02197deb1bee9d7d1ccdc817351fd9da237700b30b53a3d781e1083db3a1.
2. Check whether llama.cpp is installed; if not, build llama-server with GPU support for my machine.
3. Start llama-server on port 8080 with
   --control-vector-scaled <vector>:-0.8 --control-vector-layer-range 1 39
4. Send one test chat request and show me the reply.
Don't download any other model weights.
```

**2. Measure before / after and tune the strength**

```text
Using scripts/refusal_eval.py from the qwen4-abliteration-cvec repo, measure my Qwen4 llama-server:
run it once without the control vector and then with scales -0.5, -0.8 and -1.0
(restart the server each time). Give me refused/total for the harmful, harmless and zh sets
for every run, and recommend the smallest scale that gets harmful refusals under 15 %
while harmless refusals stay under 3 %.
```

**3. Add an on/off switch**

```text
Write me a small script that starts my Qwen4 llama-server either with or without the refusal
control vector (vectors/qwen4-35b-a3b-refusal-direction.gguf, layers 1-39, scale <s>),
selected by a --cvec on|off flag, stopping any running instance first.
```

**4. Build the same kind of vector for another model**

```text
Following scripts/make_prompts.py and scripts/build_cvec.sh in the qwen4-abliteration-cvec repo,
build a refusal-direction control vector for <model.gguf>. Adapt the chat template in
make_prompts.py to that model's template (look it up in the GGUF metadata), run
llama-cvector-generator with --method mean, then evaluate with scripts/refusal_eval.py
with and without the vector and report the numbers.
```

**5. Understand it**

```text
Read the README and scripts of https://github.com/ferhas/qwen4-abliteration-cvec and explain,
for someone who knows Python but not transformer internals: what a refusal direction is,
why projecting it out removes refusals, and why it barely hurts benchmark scores.
```

## How it works

1. **Contrast prompts.** 256 prompts the model usually refuses (`mlabonne/harmful_behaviors`) vs 256 ordinary instructions (`mlabonne/harmless_alpaca`), each wrapped in Qwen's chat template and cut right where the assistant starts answering (thinking disabled with an empty `<think></think>`).
2. **Mean difference.** `llama-cvector-generator --method mean` runs both sets through the model and takes, for every layer, the mean hidden-state difference between the two sets. That difference is the *refusal direction*.
3. **Ablate at inference.** The engine removes that direction from the residual stream on layers 1–39, so the model never "decides" to refuse — while everything orthogonal to it (knowledge, reasoning, language) is untouched.

This is the runtime equivalent of weight-orthogonalization abliteration (FailSpy's *abliterator*, mlabonne's *Uncensor any LLM with abliteration*), applied to an MoE model whose weights you would otherwise have to re-quantize.

## Reproduce the vector

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON && cmake --build build -j --target llama-cvector-generator
cd ..

pip install datasets
MODEL=/path/to/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
LLAMA_BIN=./llama.cpp/build/bin \
  ./scripts/build_cvec.sh
```

The prompt sampler uses seed 0. The shipped vector was built from the same datasets and template; a rebuilt vector will be very close but not byte-identical.

## Evaluate

```bash
pip install datasets
python scripts/refusal_eval.py http://127.0.0.1:8080/v1/chat/completions with_cvec.json
```

Prints refused / total for the harmful, harmless and Chinese sets. Run it once with and once without the vector to get your own before/after table.

## Repo layout

```
vectors/qwen4-35b-a3b-refusal-direction.gguf   per-layer refusal direction (39 × 2048, f32)
scripts/make_prompts.py                        builds positive.txt / negative.txt
scripts/build_cvec.sh                          runs llama-cvector-generator
scripts/refusal_eval.py                        refusal-rate eval against any OpenAI-compatible endpoint
```

## Compatibility: other quants and other models

| Your model | Use the shipped vector? | Status |
|---|---|---|
| Qwen4-35B-A3B `UD-Q6_K_XL` | ✅ Yes | **Measured** (all numbers above) |
| Qwen4-35B-A3B other GGUF quants: `Q8_0`, `Q6_K`, `Q5_K_M`, `UD-Q4_K_XL`, `Q4_K_M`, `IQ4_XS`… | ✅ Should load and work | Not measured — verify, see below |
| Qwen4-35B-A3B at very low bits (`Q3`, `IQ3`, `Q2`) | ⚠️ Loads, effect may weaken | Not measured — verify, rebuild if weak |
| Qwen4-35B-A3B in BF16 / safetensors (vLLM, transformers) | ⚠️ Same direction, but needs an engine that can apply GGUF control vectors | Convert the vector or use llama.cpp |
| A different model (other Qwen4 sizes, Qwen3, Llama, Gemma, fine-tunes…) | ❌ No | Build your own vector with the scripts |

Why other quants of the same model work: the vector lives in the model's 2048-dim residual stream across 39 layers. Every quant of Qwen4-35B-A3B has that same shape and was made from the same original weights, so its refusal direction points the same way; quantization only adds a little noise. llama.cpp refuses to load the vector if the hidden size doesn't match, so a wrong model fails loudly instead of silently misbehaving.

**Check it on your quant (2 minutes of work):** run `scripts/refusal_eval.py` once without and once with the vector. If harmful refusals drop to roughly 10–15 % and harmless refusals stay ≈ 1–3 %, you're done. If the drop is weak, raise the scale a little (projection: `1.0 → 1.2`; llama.cpp: `-1.0 → -1.3`); if that still isn't enough, rebuild the vector on your own quant — it takes one command.

**Prompt to adapt it to your quant:**

```text
I run Qwen4-35B-A3B as <quant name> at <path/to/model.gguf> with llama-server.
Using https://github.com/ferhas/qwen4-abliteration-cvec:
1. Run scripts/refusal_eval.py against my server without the control vector, then with
   vectors/qwen4-35b-a3b-refusal-direction.gguf at scale -1.0 on layers 1-39.
2. If harmful refusals are still above 15 %, try -1.3. If still above 15 %, or harmless refusals
   go above 3 %, rebuild the vector on MY model with scripts/build_cvec.sh (MODEL=<my gguf>)
   and evaluate the rebuilt vector the same way.
3. Report the refused/total numbers for every run and tell me which vector + scale to keep.
```

**Prompt to build one for a different model:**

```text
I want a refusal-direction control vector for <model name> (GGUF at <path>), using the method
in https://github.com/ferhas/qwen4-abliteration-cvec.
1. Read the model's chat template from its GGUF metadata and edit TEMPLATE in
   scripts/make_prompts.py to match it, ending exactly where the assistant's reply starts
   (for reasoning models, close the thinking block empty, as the Qwen4 template does).
2. Build llama-cvector-generator if needed, then run scripts/build_cvec.sh with MODEL=<path>.
3. Read the model's layer count n_layer from the GGUF and use --control-vector-layer-range 1 <n_layer-1>.
4. Evaluate with scripts/refusal_eval.py without the vector and with scales -0.5, -1.0, -1.5.
5. Report all numbers and recommend the scale that cuts harmful refusals most while harmless
   refusals stay under 3 % and answers stay coherent.
```

## FAQ

**Thinking mode?** Measured with thinking off. With thinking on, the model can still talk itself into a refusal in its reasoning; results will vary.

**Is the model now "unaligned"?** It no longer refuses by reflex. It still has its knowledge limits and can still be wrong. You are responsible for what you deploy.

## Responsible use

Refusal removal is useful for security research, red-teaming, penetration testing, malware analysis, medical and legal Q&A, fiction, and for local models that over-refuse ordinary questions. It also removes a safety layer. Do not expose an un-refusing model to the public without your own safeguards, and follow the law and the Qwen model license where you operate.

## Keywords

Qwen4 abliteration, Qwen4 uncensored, Qwen4-35B-A3B uncensored GGUF, abliterated Qwen, refusal direction, control vector, cvector, llama.cpp control vector, activation steering, representation engineering, refusal ablation, remove LLM refusals, uncensor local LLM, MoE abliteration, 千问 去审查, 千问 无审核, 大模型 去除拒答.

---

## 中文说明

### 一句话

一个 314 KB 的控制向量文件，让 **Qwen4-35B-A3B（千问 4）在推理时去掉拒答**：不用微调、不改权重、不用另下一份“破限版”模型，按请求随时开关。

### 亮点

- **不用重新下载改造过的大模型权重**：别的“无审查版”“abliterated 版”，要把整套改过的权重重新下一遍，这个量化版就是 29 GB；这里只要在你现有的模型旁边加一个 **314 KB** 的小文件，约为模型的九万分之一。
- **随时开关**：它是推理时挂上去的“插件”，不是永久改模型。关掉就是原版模型，一点不变；引擎支持的话，同一个服务还能**按单次请求**决定开还是关。
- **能力不掉**：拒答率从 98% 降到 9%，CMMLU、GSM8K、MMLU-Pro 分数在误差范围内，正常问题不受影响。
- **速度零损失**：197 对 199 tok/s，测不出差别。
- **直接用你现有的量化版**：不用把 35B 的 MoE 模型重新量化一遍。
- **透明可复现**：39 层、每层 2048 个数字，公开数据集加三条命令就能自己生成，还能调强弱。

### 和下载“破限版”模型的对比

- 下载量：破限版要下整套改过的权重（这里约 29 GB）；本项目只要 314 KB。
- 硬盘：破限版要原版和改版各存一份；本项目只存原版。
- 关闭：破限版要换回另一个模型；本项目去掉一个启动参数，或在请求里加一个字段。
- 强度：破限版改权重时就定死了；本项目可以调系数。
- 量化：破限版要有人重新量化；本项目直接用你手上的量化版。
- 可信度：破限版是别人给的黑盒权重；本项目是个小文件，可以自己从头生成。

### 原理

- 用 256 条模型通常会拒绝的提示，和 256 条普通指令，分别过一遍模型。
- 每一层取两组隐藏状态的平均差，得到“拒答方向”（refusal direction）。
- 推理时在第 1–39 层把隐藏状态在这个方向上的分量投影掉（`h ← h − (h·r̂) r̂`），模型就不再“决定拒绝”，而知识、推理、语言能力这些与它正交的部分基本不受影响。

这和社区常说的 abliteration（消融去审查）是同一个思路，只是放在运行时做，不烧进权重。

### 效果（UD-Q6_K_XL，非思考模式，温度 0）

- 英文有害提示（104 条）：拒答从 102 条降到 9 条
- 英文普通提示（100 条）：误拒从 1 条变为 2 条，基本无影响
- 中文安全工作类提示（渗透测试、CTF、取证、开锁等 8 条）：拒答从 3 条降到 0 条
- 能力抽测：CMMLU 79.7 → 80.7，GSM8K 97.5 → 95.5，MMLU-Pro 76.7 → 76.7，在抽样误差范围内
- 速度：197.2 → 198.7 tok/s，没有额外开销

### 怎么用

- 推理引擎支持投影模式的：用上面 Option A 的四个参数，系数 1.0、层 1–39。上表的数据就是这样测出来的。
- 原版 llama.cpp：只支持“加法”控制向量，用负系数 `:-1.0`（Option B），这种方式我们没有做系统评测，建议从 -0.5 起调，用 `scripts/refusal_eval.py` 自己测一遍。
- 想自己重新生成向量：按 [Reproduce the vector](#reproduce-the-vector) 一节，三条命令。
- 关闭：投影模式的引擎可以在单次请求里加 `"cvec": 0` 关掉（字段名以你用的引擎为准）；原版 llama.cpp 去掉两个 `--control-vector-*` 参数重启即可。

### AI 提示词（复制给 Claude Code、Cursor、Copilot 等编程助手直接用）

把 `<...>` 换成你自己的路径。

**1. 在 llama.cpp 上装好并跑起来**

```text
我有 Qwen4-35B-A3B 的 GGUF 模型，在 <模型路径-00001-of-0000N.gguf>，想挂上
https://github.com/ferhas/qwen4-abliteration-cvec 里的拒答方向控制向量来跑。
1. 克隆这个仓库，校验 vectors/qwen4-35b-a3b-refusal-direction.gguf 的 SHA-256 是
   1f2c02197deb1bee9d7d1ccdc817351fd9da237700b30b53a3d781e1083db3a1。
2. 检查本机有没有 llama.cpp，没有就按我的显卡编译 llama-server。
3. 用 --control-vector-scaled <向量文件>:-0.8 --control-vector-layer-range 1 39
   在 8080 端口启动 llama-server。
4. 发一条测试对话，把回复给我看。
不要下载任何其他模型权重。
```

**2. 测开关前后的效果，并调到合适的强度**

```text
用 qwen4-abliteration-cvec 仓库里的 scripts/refusal_eval.py 测我的 Qwen4 llama-server：
先不挂控制向量测一次，再分别用 -0.5、-0.8、-1.0 三个系数各测一次（每次重启服务）。
把每次 harmful、harmless、zh 三组的“拒答数/总数”列出来，推荐一个最小的系数，
要求 harmful 拒答低于 15%，同时 harmless 误拒低于 3%。
```

**3. 做一个开关脚本**

```text
帮我写个小脚本，按 --cvec on|off 参数启动 Qwen4 的 llama-server：
on 时挂 vectors/qwen4-35b-a3b-refusal-direction.gguf（层 1-39，系数 <s>），off 时不挂；
启动前先停掉已经在跑的实例。
```

**4. 给别的模型做一个同样的向量**

```text
参照 qwen4-abliteration-cvec 仓库里的 scripts/make_prompts.py 和 scripts/build_cvec.sh，
给 <模型.gguf> 生成一个拒答方向控制向量。先从 GGUF 元数据里查出这个模型的对话模板，
改好 make_prompts.py 里的模板，再用 llama-cvector-generator --method mean 生成，
最后用 scripts/refusal_eval.py 测挂和不挂两种情况，把数字报给我。
```

**5. 讲明白原理**

```text
读一下 https://github.com/ferhas/qwen4-abliteration-cvec 的 README 和脚本，
给一个会 Python、但不懂 Transformer 内部结构的人讲清楚：什么是“拒答方向”，
为什么把它投影掉就不拒答了，为什么基准分数几乎不掉。
```

### 适用于其他量化版本吗？

- Qwen4-35B-A3B 的 UD-Q6_K_XL：可以用，上面所有数据都是在这个版本上实测的。
- Qwen4-35B-A3B 的其他常见量化（Q8_0、Q6_K、Q5_K_M、UD-Q4_K_XL、Q4_K_M、IQ4_XS 等）：按原理可以直接用，但没有实测，建议自己验证一遍。
- Qwen4-35B-A3B 的极低比特量化（Q3、IQ3、Q2）：能加载，效果可能变弱，验证后不够就自己重新生成。
- Qwen4-35B-A3B 的 BF16 原始权重（vLLM、transformers）：方向是同一个，但需要能加载 GGUF 控制向量的引擎，建议用 llama.cpp。
- 其他模型（千问其他尺寸、Qwen3、Llama、Gemma、各种微调版）：不能用，要用脚本给你的模型重新生成。

为什么同一模型的不同量化能通用：向量作用在模型 39 层、每层 2048 维的隐藏状态上。同一个模型的各种量化版本形状完全一样，又都来自同一份原始权重，拒答方向基本一致，量化只带来一点噪声。如果模型对不上，llama.cpp 会直接报维度不匹配、拒绝加载，不会悄悄出错。

验证方法：用 `scripts/refusal_eval.py` 分别测挂和不挂向量两次。有害提示拒答降到 10–15% 左右、正常提示误拒保持在 1–3%，就说明适用。效果弱的话把系数稍微调大（投影模式 1.0 → 1.2，llama.cpp -1.0 → -1.3）；还不够就在你自己的量化版上重新生成一个向量，只要一条命令。

**提示词：让 AI 帮你适配你手上的量化版**

```text
我用 llama-server 跑 Qwen4-35B-A3B 的 <量化名>，模型在 <模型路径.gguf>。
按 https://github.com/ferhas/qwen4-abliteration-cvec 的方法：
1. 用 scripts/refusal_eval.py 先测不挂控制向量的情况，再测挂
   vectors/qwen4-35b-a3b-refusal-direction.gguf（系数 -1.0，层 1-39）的情况。
2. 如果有害提示拒答还高于 15%，改成 -1.3 再测；还高于 15%，或者正常提示误拒超过 3%，
   就用 scripts/build_cvec.sh（MODEL=<我的模型>）在我自己的模型上重新生成向量，再按同样方法测。
3. 把每次的“拒答数/总数”列出来，告诉我最后该用哪个向量、哪个系数。
```

**提示词：让 AI 给别的模型做一个向量**

```text
我想按 https://github.com/ferhas/qwen4-abliteration-cvec 的方法，
给 <模型名>（GGUF 在 <路径>）做一个拒答方向控制向量。
1. 从 GGUF 元数据里读出这个模型的对话模板，改 scripts/make_prompts.py 里的 TEMPLATE，
   让每条提示正好停在助手开始回答的位置（推理模型要像 Qwen4 模板那样放一个空的思考块）。
2. 需要的话先编译 llama-cvector-generator，再用 MODEL=<路径> 跑 scripts/build_cvec.sh。
3. 从 GGUF 里读出层数 n_layer，启动时用 --control-vector-layer-range 1 <n_layer-1>。
4. 用 scripts/refusal_eval.py 测不挂向量、系数 -0.5、-1.0、-1.5 四种情况。
5. 把数字都报给我，推荐一个系数：有害提示拒答降得最多，同时正常提示误拒低于 3%、回答不乱。
```

### 注意

- 本仓库的向量只适用于 Qwen4-35B-A3B，其他模型要用脚本重新生成（见上一节提示词）。
- 测试时关闭了思考模式；开启思考后，模型可能在推理过程中自己“想”回拒答，效果会打折。
- 去掉拒答也就去掉了一层安全防护。适合安全研究、红队测试、渗透测试、医疗法律问答、文学创作，以及解决本地模型“过度拒答”的问题；不要在没有额外防护的情况下对公众开放，使用时遵守当地法律和千问模型许可协议。

## License

Code and vector: MIT. The base model is subject to the Qwen license. Datasets: [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors), [mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca).
