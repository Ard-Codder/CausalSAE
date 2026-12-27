# CausalSAE API (Check4 + PRO, инструменты разработки)

Сервис отдаёт detection/steering для годового проекта CausalSAE.

Модель: `Qwen/Qwen3.5-2B-Base` + Qwen-Scope L0_100, слои 6/12/18.  
Концепты: `amazon` и `refusal`.  
Артефакты читаются из корня репозитория (`CAUSALSAE_ROOT=..`). Папка `service/` сама по себе неполная: рядом нужны `data/`, `reports/` и кэш активаций.

- API / Swagger: [http://localhost:8000/docs](http://localhost:8000/docs)
- Streamlit-демо: [http://localhost:8501](http://localhost:8501)

## Маршруты

Все маршруты описаны в Swagger: назначение, пример тела, JWT и коды ошибок.

- `GET /info` — описание сервиса и активный профиль
- `GET /health` — готовность модели
- `GET /concepts` — концепты `amazon` и `refusal`
- `GET /models` — карточка единственной модели Qwen
- `POST /detect` и `POST /forward` — вероятность концепта + top SAE features
- `POST /steer` — управляемая генерация по JWT администратора
- `GET /metrics` — сохранённые метрики CP3
- `GET /models/compare?concept=amazon` — сравнение detection/steering методов
- `GET /features/{feature_id}` — статистики SAE-признака
- `GET /experiments` — история с `limit`, `offset`, фильтром `concept`/`status`/`model`; в записи есть `dataset` и `dataset_version`
- `GET /experiments/{id}` и `GET /experiments/{id}/metrics`
- `POST /auth/login` — JWT
- `POST /experiments` — запуск detect/steer по JWT администратора
- `DELETE /experiments/{id}` — удаление по JWT (только admin)

В Swagger: `POST /auth/login` → скопировать `access_token` → **Authorize**. Публичные вызовы токен не требуют.

## Данные, веса и кэш

Запускайте сервис из `service/`. Docker Compose монтирует корень репозитория в контейнер как `/data/causalsae` (`..:/data/causalsae:ro`). Без этих файлов `/detect`, `/forward`, `/steer` вернут 503, а `/metrics` и `/models/compare` — 404.

Нужны на диске рядом с `service/`:

- `data/prompts/amazon_best.csv`
- `data/prompts/refusal_best.csv`
- `data/cache/activations/qwen35_cp3/amazon/`: `meta.json`, `residual_last.npz`, `sae_features.npz`
- `data/cache/activations/qwen35_cp3/refusal/`: `meta.json`, `residual_last.npz`, `sae_features.npz`
- `reports/cp3_summary.json`
- `reports/cp3_detection_best.csv`
- `reports/cp3_steering.csv`

Кэш активаций для `amazon` и `refusal` лежит в репозитории: после `git clone` эти файлы уже на месте. Веса модели в git не кладутся. Если кэша нет, `/forward` вернёт 503.

Веса тоже не кладутся в образ и в git. При первом старте сервис скачает:

- модель [Qwen/Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base)
- SAE `qwen-scope-3.5-2b-base-w32k-l100` ([Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100)), слои 6/12/18

Скачать заранее на хост:

```bash
uv run hf download Qwen/Qwen3.5-2B-Base
uv run hf download Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100
```

Если локальный HuggingFace-кэш уже есть, укажите его в `.env`:

```bash
HF_CACHE_BIND=C:/Users/<user>/.cache/huggingface
```

На Linux/macOS обычно `HF_CACHE_BIND=$HOME/.cache/huggingface`. Тогда Compose монтирует этот каталог в `/data/hf`. Если `HF_CACHE_BIND` не задан, Compose создаёт пустой volume `hfcache`, и контейнер качает веса из сети при первом `MODEL_LOAD=true`. Для gated-репозитория может понадобиться `HF_TOKEN`.

## Запуск в Docker

Нужны Docker и Docker Compose. Сборка ставит зависимости через **uv** (`uv.lock` + `uv sync --frozen`).

```bash
cd service
python3 init_env.py  # один раз перед первым запуском
docker compose up --build
```

В Windows выполните `py init_env.py`. Скрипт создаёт локальный `.env` из `.env.example` и генерирует независимые секреты. При наличии `.env` он завершится без перезаписи.

Если обновляете старую установку, задайте в `.env` случайный `JWT_SECRET` длиной от 32 символов, пароли `DEMO_PASSWORD` и `VIEWER_PASSWORD` до 72 байт UTF-8 и `POSTGRES_PASSWORD`. Для существующего тома `pgdata` укажите действующий пароль PostgreSQL. Для новой базы используйте пароль из URL-безопасных символов. При смене паролей пользователей пересоздайте API через `docker compose up -d --force-recreate api`. Уже выданные JWT действуют до истечения срока или смены ключа.

Приложение: http://localhost:8000  
Демо: http://localhost:8501  
Postgres: localhost:5432 (пользователь `causalsae`, пароль из `POSTGRES_PASSWORD`)

По умолчанию в контейнере `DEVICE=cpu` и `MODEL_LOAD=true`: поднимается живая Qwen, не stub. Пока модель грузится, `GET /health` вернёт `model_ready=false`, а `/detect` `/forward` `/steer` — 503.

Проверка:

```bash
curl http://localhost:8000/info
```

Ожидаемый фрагмент ответа:

```json
{
  "name": "CausalSAE API",
  "model": "Qwen/Qwen3.5-2B-Base",
  "profile": "qwen",
  "concepts": ["amazon", "refusal"],
  "docs": "/docs"
}
```

Detect / forward:

```bash
curl -X POST http://localhost:8000/forward \
  -H "Content-Type: application/json" \
  -d '{"text":"This product is great","concept":"amazon"}'
```

Windows PowerShell:

```powershell
curl.exe -X POST http://localhost:8000/forward -H "Content-Type: application/json" --data-binary "{\"text\":\"This product is great\",\"concept\":\"amazon\"}"
```

Ожидается `200`. Пример ответа на CPU, профиль `qwen`. Поля `experiment_id` и `probability` зависят от прогона и уже записанной истории:

```json
{
  "experiment_id": 87,
  "concept": "amazon",
  "layer": 18,
  "probability": 0.9985582232475281,
  "label": "positive",
  "top_features": [
    {"feature_id": 461, "activation": 6.052511692047119, "coef": 0.0750928670167923},
    {"feature_id": 9437, "activation": 1.0684959888458252, "coef": 0.11359348893165588},
    {"feature_id": 10954, "activation": 2.3383145332336426, "coef": 0.044850025326013565},
    {"feature_id": 20643, "activation": 4.709656715393066, "coef": 0.018374571576714516},
    {"feature_id": 10283, "activation": 0.7205404043197632, "coef": 0.09881241619586945}
  ]
}
```

## Модель

Сервис всегда работает на профиле `qwen`. Отдельный `POST /models/select` не нужен.

```bash
curl http://localhost:8000/models
curl http://localhost:8000/health
curl "http://localhost:8000/models/compare?concept=amazon"
```

## Миграции и начальные данные

В контейнере `entrypoint.sh` сам выполняет:

```bash
uv run alembic upgrade head
uv run python -m app.seed
```

Локально на пустой Postgres:

```bash
cd service
uv sync --group dev
# Проверьте DATABASE_URL в .env перед миграцией.
uv run alembic upgrade head
uv run python -m app.seed
```

Seed создаёт пользователей `demo`/`viewer` и импортирует историю из `reports/cp3_steering.csv`.

## JWT

В Swagger откройте `POST /auth/login` и подставьте `DEMO_USERNAME` и `DEMO_PASSWORD` из `.env`. Скопируйте `access_token` в **Authorize**. Для проверки роли viewer используйте `VIEWER_USERNAME` и `VIEWER_PASSWORD`. В примере curl замените плейсхолдер паролем администратора.

```bash
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"demo","password":"<DEMO_PASSWORD>"}'
```

Дальше: `Authorization: Bearer <access_token>`.

Запуск эксперимента:

```bash
curl -X POST http://localhost:8000/experiments \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"kind":"detect","concept":"amazon","text":"This product is great"}'
```

Удаление:

```bash
curl -X DELETE http://localhost:8000/experiments/1 \
  -H "Authorization: Bearer <token>"
```

Без токена — `401`. Пользователь `viewer` — `403`.

## Пагинация

Фильтр применяется до нарезки страницы, сортировка по `id`:

```bash
curl "http://localhost:8000/experiments?limit=2&offset=0&concept=amazon&status=done"
curl "http://localhost:8000/experiments?limit=2&offset=2&concept=amazon&status=done"
```

`limit<=0` или `offset<0` → `422`. Пустой фильтр → `{"items":[], ...}`.

## Тесты

Проверка Check4 для куратора — Docker с `MODEL_LOAD=true` и живой Qwen.

Автотесты не грузят веса: в pytest выставляется `MODEL_LOAD=false`, тогда включается `StubRuntime`, отдельная SQLite. Stub нужен только тестам и не используется в `docker compose up`.

```bash
cd service
uv sync --group dev
uv run pytest -q
uv run ruff check app tests
uv run mypy app tests
```

Покрыты: `GET /info`, основной `POST /detect` и `POST /forward`, `422`, `401` без токена, `403` для viewer, неверный и просроченный JWT, Check4-маршруты, пагинация, DELETE, `GET /models` и заполненные описания OpenAPI. Для PRO также должны чисто проходить `ruff` и `mypy`.

## Как связан один запрос `POST /steer`

1. FastAPI проверяет JWT администратора через `Depends(require_admin)`, принимает JSON и валидирует его схемой `SteerRequest` (Pydantic v2). Ошибка диапазона `strength` или неизвестный `concept` → 422.
2. Роут `steer()` не открывает БД сам: сессия приходит через `Depends(get_db)`, runtime модели — через `Depends(get_runtime)`.
3. `services.run_steer` проверяет, что модель загружена и слой разрешён для активного профиля, затем вызывает `runtime.steer(...)`.
4. Runtime ставит hook на слой, генерирует текст, считает clf/TTR/repetition.
5. Результат пишется в таблицу `experiments` через SQLAlchemy и возвращается как `SteerResponse`.

`POST /steer`, `POST /experiments` и `DELETE /experiments/{id}` требуют JWT через `Depends(require_admin)`.

## Streamlit

В Docker UI поднимается вместе с API. Слои 6/12/18 берутся из профиля Qwen. Detect доступен публично. Для Steer войдите в боковой панели с учётными данными администратора из `.env`. Публичные `/detect` и `/forward` записывают прогнозы в историю без автора.

Локально:

```bash
uv sync --group ui
$env:API_URL="http://localhost:8000"
uv run streamlit run ui/app.py
```

## Локальный запуск API без Docker

```bash
cd service
uv sync --group dev
uv run uvicorn app.main:app --reload --port 8000
```

Для живых `/detect` и `/steer` задайте `MODEL_LOAD=true` и доступ к весам и кэшу в корне репозитория.
