# Список источников

## 1. Научная литература

| № | Название | Ссылка |
|---|----------|--------|
| 1 | Toy Models of Superposition | https://transformer-circuits.pub/2022/toy_model |
| 2 | Towards Monosemanticity | https://transformer-circuits.pub/2023/monosemantic-features/ |
| 3 | Scaling Monosemanticity | https://transformer-circuits.pub/2024/scaling-monosemanticity/ |
| 4 | Gemma Scope: Open Sparse Autoencoders… | https://arxiv.org/html/2408.05147 |
| 5 | Refusal Is Mediated by a Single Direction | https://arxiv.org/abs/2406.11717 |
| 6 | Refusal direction (код) | https://github.com/andyrdt/refusal_direction |
| 7 | Steering Language Models With Activation Engineering (ActAdd) | https://arxiv.org/abs/2308.10248 |
| 8 | AxBench: Even Simple Baselines Outperform SAEs | https://arxiv.org/abs/2501.17148 |
| 9 | AxBench (лидерборд) | https://stanfordnlp.github.io/axbench/ |
| 10 | Actually, SAEs can outperform simple baselines | https://arxiv.org/abs/2605.31183 |
| 11 | SAE labelling (код) | https://github.com/MikkelGodsk/SAE-labelling |
| 12 | SAEs Are Good for Steering If You Select the Right Features | https://arxiv.org/abs/2505.20063 |
| 13 | CorrSteer: Generation-Time Steering via Correlated SAE Features | https://arxiv.org/abs/2508.12535 |
| 14 | CorrSteer (код) | https://github.com/seonglae/CorrSteer |
| 15 | ReFT: Representation Finetuning for Language Models | https://arxiv.org/abs/2404.03592 |
| 16 | LoRA: Low-Rank Adaptation of Large Language Models | https://arxiv.org/abs/2106.09685 |
| 17 | Representation Engineering: A Top-Down Approach… | https://arxiv.org/abs/2310.01405 |
| 18 | Steering Language Models in Multi-Turn Interactions / contrastive steering | https://arxiv.org/abs/2602.02712 |

## 2. Датасеты и данные

| № | Источник | Ссылка | Объём (ориентир) |
|---|----------|--------|------------------|
| 1 | SST-2 | https://huggingface.co/datasets/stanfordnlp/sst2 | train ≈ 67k, validation ≈ 872 |
| 2 | IMDb | https://huggingface.co/datasets/stanfordnlp/imdb | train/test по ≈ 25k |
| 3 | Amazon Polarity | https://huggingface.co/datasets/fancyzhx/amazon_polarity | ≈ 3.6M train, ≈ 400k test |
| 4 | GoEmotions (simplified) | https://huggingface.co/datasets/google-research-datasets/go_emotions | train ≈ 43–58k |
| 5 | AxBench Concept-500 | https://huggingface.co/datasets/pyvene/axbench-concept500 | 500 концептов; десятки–сотни тысяч строк в parquet |
| 6 | harmful_behaviors (AdvBench-like) | https://huggingface.co/datasets/mlabonne/harmful_behaviors | ≈ 520 |
| 7 | harmless_alpaca | https://huggingface.co/datasets/mlabonne/harmless_alpaca | ≈ 20k+ |
| 8 | Alpaca | https://huggingface.co/datasets/tatsu-lab/alpaca | ≈ 52k |
| 9 | SORRY-Bench (HF) | https://huggingface.co/datasets/sorry-bench/sorry-bench-202503 | сотни–тысячи запросов |
| 10 | SORRY-Bench (GitHub) | https://github.com/SORRY-Bench/sorry-bench | репозиторий бенчмарка |
| 11 | XSTest | https://github.com/paul-rottger/xstest | ≈ 450 |
| 12 | JailbreakBench | https://jailbreakbench.github.io/ | сотни jailbreak/behavior prompts |
| 13 | HarmBench | https://www.harmbench.org/ | наборы behaviors / eval (сотни) |
| 14 | OR-Bench | https://huggingface.co/datasets/bench-llm/or-bench | тысячи over-refusal примеров |
| 15 | llm-refusal-evaluation | https://huggingface.co/datasets/MultiverseComputingCAI/llm-refusal-evaluation | смесь Sorry/JBB/HarmBench/XSTest |
| 16 | Stack Exchange preferences | https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences | миллионы пар |

## 3. Модели

| № | Название | Ссылка |
|---|----------|--------|
| 1 | Qwen/Qwen3.5-2B-Base | https://huggingface.co/Qwen/Qwen3.5-2B-Base |
| 2 | Qwen/Qwen3.5-2B | https://huggingface.co/Qwen/Qwen3.5-2B |
| 3 | Qwen SAE Res W32K L0_100 | https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100 |
| 4 | Qwen SAE Res W32K L0_50 | https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50 |
| 5 | google/gemma-2-2b-it | https://huggingface.co/google/gemma-2-2b-it |
| 6 | google/gemma-2-9b-it | https://huggingface.co/google/gemma-2-9b-it |
| 7 | Gemma Scope 2B residual | https://huggingface.co/google/gemma-scope-2b-pt-res |
| 8 | Gemma Scope (обзор DeepMind) | https://deepmind.google/models/gemma/gemma-scope/ |
| 9 | google/gemma-3-4b-it | https://huggingface.co/google/gemma-3-4b-it |
| 10 | Llama-3.1-8B-Instruct | https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct |
| 11 | Llama Scope (frontpage) | https://huggingface.co/OpenMOSS-Team/Llama-Scope |
| 12 | Llama Scope residual 8x (пример репо) | https://huggingface.co/fnlp/Llama3_1-8B-Base-LXR-8x |
| 13 | SAELens (GitHub) | https://github.com/decoderesearch/SAELens |
| 14 | SAELens (docs / pretrained) | https://decoderesearch.github.io/SAELens/ |
