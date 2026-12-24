OPENAPI_TAGS = [
    {
        "name": "info",
        "description": "Описание сервиса, готовность модели, концепты и сохранённые метрики CP3.",
    },
    {
        "name": "auth",
        "description": "Выдача JWT. Логин demo / demo-pass даёт роль admin, viewer / viewer-pass — роль viewer.",
    },
    {
        "name": "models",
        "description": (
            "Карточка единственной модели Qwen. "
            "Переключать профиль не нужно: сервис всегда работает на qwen."
        ),
    },
    {
        "name": "ml",
        "description": "Живой inference: detection, Check4 POST /forward, steering и сравнение методов CP3.",
    },
    {
        "name": "experiments",
        "description": "История экспериментов в Postgres: список, карточка, метрики, запуск по JWT и удаление.",
    },
]

APP_DESCRIPTION = """
Сервис CP4 для годового проекта CausalSAE.

Модель: `Qwen/Qwen3.5-2B-Base` + SAE Qwen-Scope L0_100, слои 6/12/18.
Концепты: `amazon` (тональность отзыва) и `refusal` (вредный/безвредный запрос).

## Как пользоваться Swagger

1. Откройте `/docs`.
2. Публичные маршруты можно вызывать сразу: `GET /info`, `GET /health`,
   `POST /forward`, `POST /detect`, `GET /experiments`.
3. Для защищённых маршрутов сначала выполните `POST /auth/login` с телом `{"username":"demo","password":"demo-pass"}`.
4. Нажмите **Authorize**, вставьте `access_token` без слова Bearer.
5. После этого доступны `POST /experiments` и `DELETE /experiments/{id}`.

`POST /forward` и `POST /detect` принимают один и тот же JSON и возвращают вероятность концепта.
Для `amazon` сервис сам оборачивает сырой отзыв в тот же prompt, на котором обучался probe CP3.

Пока `GET /health` возвращает `model_ready=false`, маршруты inference отвечают `503`.
""".strip()

OpenApiResponses = dict[int | str, dict[str, str]]

RESP_401: OpenApiResponses = {401: {"description": "Нет токена, токен неверный или просрочен."}}
RESP_403: OpenApiResponses = {
    403: {"description": "Пользователь вошёл, но роль viewer не может менять данные."}
}
RESP_404: OpenApiResponses = {404: {"description": "Запись или артефакт не найдены."}}
RESP_422: OpenApiResponses = {422: {"description": "Ошибка валидации входных данных."}}
RESP_503: OpenApiResponses = {503: {"description": "Модель ещё загружается или кэш/веса недоступны."}}
RESP_AUTH: OpenApiResponses = {**RESP_401, **RESP_403}
RESP_ML: OpenApiResponses = {**RESP_422, **RESP_503}
