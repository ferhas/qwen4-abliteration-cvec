# Qwen4 Abliteration via Control Vector: Uncensor Qwen4-35B-A3B Without Retraining

**Remove refusals from Qwen4-35B-A3B at inference time — no fine-tuning, no weight editing, a 314 KB file you can switch on and off per request.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Model](https://img.shields.io/badge/model-Qwen4--35B--A3B-blue)
![Format](https://img.shields.io/badge/format-GGUF-green)
![Method](https://img.shields.io/badge/method-refusal%20direction%20ablation-purple)

[中文说明](#中文说明) · [Results](#results) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Reproduce](#reproduce-the-vector)

---

This repo publishes a **per-layer refusal-direction control vector (cvec) for Qwen4-35B-A3B** and the full recipe to rebuild and evaluate it. Loaded in *projection* mode, it removes the model's "I can't help with that" direction from the residual stream at every layer — the same idea as **abliteration** ([Arditi et al., 2024, *Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717)), but applied at runtime instead of baked into the weights.

Why runtime instead of an abliterated checkpoint?

- **Keep one model.** No second 30 GB+ GGUF to download, quantize and store.
- **Toggle per request.** The same server can answer with or without the refusal direction.
- **Works on your existing quant.** Built and tested on the Unsloth `UD-Q6_K_XL` GGUF.
- **Tiny and auditable.** 39 layers × 2048 floats. Inspect it, diff it, rebuild it.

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

If your inference engine supports projecting a control vector out of the hidden state (removing its component, `h ← h − (h·r̂) r̂` per layer), load it like this. These are the exact flags we run in production:

```bash
--control-vector-scaled qwen4-35b-a3b-refusal-direction.gguf:1.0 \
--control-vector-layer-range 1 39 \
--cvec-mode project \
--cvec-dir per-layer
```

Projection is the safer choice: it only removes the refusal component and does nothing when a prompt doesn't activate it, which is why harmless-prompt quality is unchanged.

### Option B — stock llama.cpp (additive steering)

Upstream `llama-server` / `llama-cli` *add* control vectors (`h ← h + s·v`) rather than project them. Subtracting the direction gives a similar effect:

```bash
llama-server -m Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --control-vector-scaled qwen4-35b-a3b-refusal-direction.gguf:-1.0 \
  --control-vector-layer-range 1 39
```

> Not benchmarked. Additive steering pushes *every* prompt, so start around `-0.5` to `-1.0` and check output quality with `scripts/refusal_eval.py`. Too large a magnitude degrades coherence.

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

## FAQ

**Does it work on other Qwen4 quants?** The direction lives in the 2048-dim residual stream, which is the same across quants of Qwen4-35B-A3B. Other quants should work; only `UD-Q6_K_XL` is measured.

**Other models?** No — the vector is model-specific. Use the scripts to build one for your model.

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

### 注意

- 向量只适用于 Qwen4-35B-A3B，其他模型要用脚本重新生成。
- 测试时关闭了思考模式；开启思考后，模型可能在推理过程中自己“想”回拒答，效果会打折。
- 去掉拒答也就去掉了一层安全防护。适合安全研究、红队测试、渗透测试、医疗法律问答、文学创作，以及解决本地模型“过度拒答”的问题；不要在没有额外防护的情况下对公众开放，使用时遵守当地法律和千问模型许可协议。

## License

Code and vector: MIT. The base model is subject to the Qwen license. Datasets: [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors), [mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca).
