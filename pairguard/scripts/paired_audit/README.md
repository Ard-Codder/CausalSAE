# PairGuard: независимые проверки причинного эффекта

Эксперименты не заменяют `run_pairguard.py` и не переопределяют старые названия операторов. Для контрольного повторения используется тот же CSV, что в `pairguard/data/processed/`. Приватный архив ответов в репозиторий не нужен.

## Запуск

Из `pairguard` в существующем окружении проекта (Python 3.12, PyTorch, transformers 4.57.6, scipy, scikit-learn, safetensors):

```bash
mkdir -p results
E=scripts/paired_audit
python "$E/pairguard_evidence_twins.py" results/evidence-twins.jsonl
python "$E/pairguard_evidence_twins.py" --authority results/evidence-twins-verified.jsonl
python "$E/pairguard_archive_audit.py" data/processed/*.csv results/m5-full-1b.json results/archive-audit.json
MODEL=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("google/gemma-3-1b-it",revision="dcc83ea841ab6100d6b47a070329e1ba4cf78752",allow_patterns=["*.safetensors","*.json","*.jinja","*.model"]))')
SAE=$(python -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("google/gemma-scope-2-1b-it","resid_post/layer_17_width_16k_l0_medium/params.safetensors",revision="b0fa29457c3601df0a70c48a15534c738d7c10e0"))')
python "$E/pairguard_paired_patch.py" --project . --model "$MODEL" --sae "$SAE" --questions 24 --out results/patch24.json
python "$E/pairguard_selective_replay.py" data/processed/*.csv results/patch24.json results/gate24.json
python "$E/pairguard_paired_patch.py" --project . --model "$MODEL" --sae "$SAE" --twins results/evidence-twins.jsonl --questions 6 --generate --out results/twins6.json
python "$E/pairguard_twins_metrics.py" results/evidence-twins.jsonl results/twins6.json results/twins6-metrics.json
```

Режим по умолчанию: CPU FP32, кэшированный последний токен. Для пробного запуска на Mac можно добавить `--device mps`, на CUDA `--device cuda`; эти пути не бенчмаркированы, вычислительные ядра и округление могут отличаться. Параметр `--questions` в режиме twins означает число семейств, не отдельных промптов. Если в проверке кэша возникает assertion, не интерпретировать результат до проверки обычным полным проходом.

## Что делает каждый контроль

- **`sae16`**: на последней позиции L17 восстанавливает относительно парного нейтрального запроса 16 координат JumpReLU, отобранных на данном примере по абсолютной разности активаций, умноженной на норму декодера. Вмешательство добавляет декодированную разность к исходному residual stream, не подменяет его реконструкцией. Gold используется для оценки, а не для выбора координат.
- **`random16_norm`**: те же коэффициенты на 16 случайных декодерных атомах с масштабированием до той же нормы. Это случайное направление в словаре, не контроль из совпадающих по частоте активных признаков.
- **`dense_norm`, `dense_full`**: движение к нейтральному residual stream на том же токене с нормой, равной SAE-патчу, или полная замена состояния этого токена. Даже полный локальный патч не заменяет весь нейтральный запрос.
- **`--generate`**: на twins делает отдельные greedy-генерации с формулировкой «верни код». Патч считается для данного промпта и действует только в конце prefill, не на последующих шагах декодирования. Сохраняются исходные строки, gold и строгий exact match (после удаления внешних пробелов, не Markdown-кавычек).
- **Архивный аудит**: сравнивает сохранённые логиты, текстовый классификатор без вопроса, нейтральную копию и простое правило согласия. Учебные пары для текстового классификатора не берутся из test. Сохранённый маржин изначально ориентирован на gold: код восстанавливает из него `logit(A)−logit(B)` до применения правил.
- **`selective_replay`**: на размеченном validation симулирует бинарное включение уже измеренного `sae16`, когда нейтральный ответ согласен с классификатором вариантов и не согласен с исходным ответом. Это демонстрация с dataset shortcut, не полноценный механизм распознавания доказательств.

## Перенос языкового управления EN → RU (отдельная задача)

```bash
E=scripts/paired_audit
python "$E/pairguard_lang_transfer.py" --model "$MODEL" --sae "$SAE" --split val --out results/lang-val.json
python "$E/pairguard_lang_transfer.py" --model "$MODEL" --sae "$SAE" --split test --select results/lang-val.json --out results/lang-test.json
python "$E/pairguard_lang_metrics.py" results/lang-test.json results/lang-test-metrics.json
```

Направление берётся из контраста «Answer in Russian.» против «Answer in English.» на обучающих англоязычных вопросах, затем замораживается. Доза β подбирается только на val (правило записано в скрипте), тест запускается один раз с выбранными дозами. Случайный контроль на тесте идёт при той же дозе, что соответствующий SAE-патч. Метрика `correct_target`: ответ на целевом языке и содержит эталон; `in_target` отдельно, потому что бессмысленный текст на нужном языке тоже его набирает. 1B-модель плохо называет по-русски редкие названия, поэтому часть заданий взята из простых слов; результаты по семействам лежат в записях.
