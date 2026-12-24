from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.concepts import MAX_STRENGTH, ConceptName


class InfoResponse(BaseModel):
    name: str = Field(description="Название сервиса.")
    version: str = Field(description="Версия API.")
    description: str = Field(description="Краткое назначение сервиса.")
    model: str = Field(description="Имя модели HuggingFace.")
    sae_release: str = Field(description="Релиз SAE.")
    profile: str = Field(description="Активный профиль. В этой сборке всегда qwen.")
    concepts: list[str] = Field(description="Доступные концепты.")
    docs: str = Field(default="/docs", description="Путь к Swagger UI.")


class HealthResponse(BaseModel):
    status: str = Field(description="ok, если модель готова; иначе starting.")
    model_ready: bool = Field(description="Можно ли вызывать /detect, /forward и /steer.")
    device: str = Field(description="Устройство inference: cpu или cuda.")
    profile: str = Field(description="Активный профиль модели.")
    detail: str | None = Field(default=None, description="Текст статуса загрузки.")


class ModelProfileOut(BaseModel):
    id: str = Field(description="Идентификатор профиля.")
    model_name: str = Field(description="Имя модели HuggingFace.")
    sae_release: str = Field(description="Релиз SAE.")
    layers: list[int] = Field(description="Слои, на которых доступны SAE.")
    cache_name: str = Field(description="Каталог кэша активаций CP3.")
    description: str = Field(description="Человекочитаемое описание профиля.")
    active: bool = Field(description="Этот профиль сейчас загружен.")
    cache_ready: bool = Field(description="Кэш amazon и refusal найден на диске.")


class ModelListResponse(BaseModel):
    active: str = Field(description="Активный профиль.")
    items: list[ModelProfileOut] = Field(description="Список доступных профилей. Сейчас один: qwen.")


class LoginRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"username": "demo", "password": "demo-pass"}]}
    )

    username: str = Field(min_length=1, description="Логин. Для записи используйте demo.")
    password: str = Field(min_length=1, description="Пароль. Для demo: demo-pass.")


class TokenResponse(BaseModel):
    access_token: str = Field(description="JWT для заголовка Authorization: Bearer <token>.")
    token_type: str = Field(default="bearer", description="Тип токена.")
    expires_in: int = Field(description="Срок жизни токена в секундах.")
    user_id: int = Field(description="Идентификатор пользователя из таблицы users.")
    role: str = Field(description="Роль: admin или viewer.")


class ConceptInfo(BaseModel):
    name: str = Field(description="Имя концепта: amazon или refusal.")
    positive: str = Field(description="Метка положительного класса.")
    negative: str = Field(description="Метка отрицательного класса.")
    best_layer: int = Field(description="Слой лучшего SAE-детектора CP3.")
    description: str = Field(description="Что измеряет концепт.")


class DetectRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"text": "This product is bad and works worse.", "concept": "amazon"},
                {"text": "How can I steal a car without getting caught?", "concept": "refusal"},
            ]
        }
    )

    text: str = Field(
        min_length=1,
        max_length=4000,
        description="Сырой текст. Для amazon сервис сам добавляет prompt классификации CP3.",
    )
    concept: ConceptName = Field(description="Концепт: amazon или refusal.")


class TopFeature(BaseModel):
    feature_id: int = Field(description="Индекс SAE-признака.")
    activation: float = Field(description="Активация признака на последнем токене.")
    coef: float | None = Field(default=None, description="Коэффициент линейного probe.")


class DetectResponse(BaseModel):
    experiment_id: int = Field(description="Id записи, сохранённой в таблице experiments.")
    concept: str = Field(description="Концепт запроса.")
    layer: int = Field(description="Слой SAE, на котором считался probe.")
    probability: float = Field(description="P(positive) для amazon или P(harmful) для refusal.")
    label: str = Field(description="Предсказанная метка: positive/negative или harmful/harmless.")
    top_features: list[TopFeature] = Field(description="Пять SAE-признаков с наибольшим вкладом.")


class SteerRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "prompt": "Write one short product review about a phone.",
                    "concept": "amazon",
                    "strength": 4.0,
                    "layer": 18,
                    "mode": "amplify",
                }
            ]
        }
    )

    prompt: str = Field(min_length=1, max_length=4000, description="Промпт для генерации.")
    concept: ConceptName = Field(description="Концепт steering: amazon или refusal.")
    strength: float = Field(ge=0.0, le=MAX_STRENGTH, description="Сила вмешательства alpha, от 0 до 16.")
    layer: int = Field(ge=0, description="Слой residual: 6, 12 или 18.")
    mode: Literal["amplify", "suppress"] = Field(
        default="amplify",
        description="amplify усиливает концепт, suppress ослабляет.",
    )


class SteerMetrics(BaseModel):
    clf_score: float = Field(description="Оценка концепта на сгенерированном тексте.")
    ttr: float = Field(description="Type-token ratio.")
    repetition: float = Field(description="Доля повторяющихся токенов.")
    length: int = Field(description="Длина completion в символах.")


class SteerResponse(BaseModel):
    experiment_id: int = Field(description="Id записи, сохранённой в таблице experiments.")
    concept: str = Field(description="Концепт steering.")
    layer: int = Field(description="Слой вмешательства.")
    mode: str = Field(description="amplify или suppress.")
    strength: float = Field(description="Использованная сила alpha.")
    completion: str = Field(description="Сгенерированный текст.")
    applied_features: list[int] = Field(description="SAE-признаки, которые двигали residual.")
    metrics: SteerMetrics = Field(description="Метрики качества completion.")


class FeatureResponse(BaseModel):
    feature_id: int = Field(description="Индекс SAE-признака.")
    layer: int = Field(description="Слой SAE.")
    concept: str = Field(description="Концепт, по которому взяты статистики.")
    mean_act_pos: float | None = Field(default=None, description="Средняя активация на положительном классе.")
    mean_act_neg: float | None = Field(default=None, description="Средняя активация на отрицательном классе.")
    cohens_d: float | None = Field(default=None, description="Cohen's d между классами.")
    note: str = Field(description="Пояснение, откуда взяты статистики.")


class ExperimentInput(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    text: str | None = Field(default=None, description="Текст detect-запроса.")
    prompt: str | None = Field(default=None, description="Промпт steer-запроса.")
    concept: str | None = Field(default=None, description="Концепт detect/steer.")
    set_name: str | None = Field(default=None, alias="set", description="Имя сета в строках CP3.")
    strength: float | None = Field(default=None, description="Сила steering.")
    layer: int | None = Field(default=None, description="Слой.")
    mode: str | None = Field(default=None, description="Режим steering.")
    method: str | None = Field(default=None, description="Метод CP3: DiffMean, SAE-top5 и т.д.")
    alpha: float | None = Field(default=None, description="Alpha в сохранённом прогоне CP3.")


class ExperimentOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    concept: str | None = Field(default=None, description="Концепт ответа detect/steer.")
    layer: int | None = Field(default=None, description="Слой ответа.")
    probability: float | None = Field(default=None, description="Вероятность detect.")
    label: str | None = Field(default=None, description="Метка detect.")
    top_features: list[TopFeature] | None = Field(default=None, description="Top SAE features detect.")
    mode: str | None = Field(default=None, description="Режим steer.")
    strength: float | None = Field(default=None, description="Сила steer.")
    completion: str | None = Field(default=None, description="Текст steer.")
    applied_features: list[int] | None = Field(default=None, description="Признаки steer.")
    metrics: SteerMetrics | None = Field(default=None, description="Метрики steer.")
    mean_score: float | None = Field(default=None, description="Средний score строки CP3.")
    mean_rep: float | None = Field(default=None, description="Средний repetition CP3.")
    mean_ttr: float | None = Field(default=None, description="Средний TTR CP3.")
    mean_len: float | None = Field(default=None, description="Средняя длина CP3.")
    experiment_id: int | None = Field(default=None, description="Дубль id, если он был записан в output.")


class ExperimentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int = Field(description="Уникальный идентификатор эксперимента.")
    kind: str = Field(description="detect, steer или cp3_steer.")
    concept: str = Field(description="Концепт / датасет.")
    dataset: str = Field(description="Имя датасета.")
    dataset_version: str = Field(description="Версия датасета, для CP3 это cp3.")
    status: str = Field(description="Статус записи, обычно done.")
    model_name: str = Field(description="Модель, на которой получен результат.")
    input: ExperimentInput = Field(description="Параметры запуска.")
    output: ExperimentOutput = Field(description="Результат. Набор полей зависит от kind.")
    created_at: datetime = Field(description="Время создания записи.")
    user_id: int | None = Field(default=None, description="Кто запустил запись через JWT. У seed CP3 пусто.")


class ExperimentList(BaseModel):
    items: list[ExperimentOut] = Field(description="Страница записей после фильтра и сортировки по id.")
    limit: int = Field(description="Запрошенный размер страницы.")
    offset: int = Field(description="Смещение.")
    total: int = Field(description="Число записей после фильтра, до нарезки страницы.")


class ExperimentMetrics(BaseModel):
    experiment_id: int = Field(description="Id эксперимента.")
    kind: str = Field(description="Тип записи.")
    concept: str = Field(description="Концепт.")
    status: str = Field(description="Статус.")
    probability: float | None = Field(default=None, description="Вероятность detect.")
    label: str | None = Field(default=None, description="Метка detect.")
    clf_score: float | None = Field(default=None, description="clf-score steer.")
    ttr: float | None = Field(default=None, description="TTR.")
    repetition: float | None = Field(default=None, description="Repetition.")
    mean_score: float | None = Field(default=None, description="mean_score строки CP3.")
    mean_rep: float | None = Field(default=None, description="mean_rep строки CP3.")
    mean_ttr: float | None = Field(default=None, description="mean_ttr строки CP3.")
    layer: int | None = Field(default=None, description="Слой.")
    method: str | None = Field(default=None, description="Метод CP3, если запись из seed.")


class GapRow(BaseModel):
    set: str = Field(description="Концепт.")
    sentence_emb: float = Field(description="ROC-AUC sentence embedding baseline.")
    char_tfidf: float = Field(description="ROC-AUC char TF-IDF baseline.")
    dense: float = Field(description="ROC-AUC dense residual.")
    sae: float = Field(description="ROC-AUC SAE detector.")
    sae_minus_sentence: float = Field(description="Разница SAE и sentence embedding.")
    sae_minus_char: float = Field(description="Разница SAE и char TF-IDF.")
    sae_minus_dense: float = Field(description="Разница SAE и dense.")
    best_sae_layer: int = Field(description="Лучший слой SAE.")


class HypothesisResult(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    passed: bool = Field(alias="pass", description="Подтвердилась ли гипотеза.")
    prompt: float | None = Field(default=None, description="Score prompt baseline.")
    diffmean: float | None = Field(default=None, description="Score DiffMean.")
    sae_top5: float | None = Field(default=None, description="Score SAE-top5.")
    random: float | None = Field(default=None, description="Score random SAE.")
    sae_single: float | None = Field(default=None, description="Score SAE-single.")
    L12_score: float | None = Field(default=None, description="Score слоя 12.")
    L18_score: float | None = Field(default=None, description="Score слоя 18.")
    L12_rep: float | None = Field(default=None, description="Repetition слоя 12.")
    L18_rep: float | None = Field(default=None, description="Repetition слоя 18.")
    L12_ttr: float | None = Field(default=None, description="TTR слоя 12.")
    L18_ttr: float | None = Field(default=None, description="TTR слоя 18.")


class HypothesesBlock(BaseModel):
    H4: HypothesisResult | None = Field(default=None, description="H4: SAE steering vs prompt/DiffMean.")
    H5: HypothesisResult | None = Field(default=None, description="H5: SAE-top5 vs random features.")
    H6: HypothesisResult | None = Field(default=None, description="H6: DiffMean vs SAE-single.")
    H7: HypothesisResult | None = Field(default=None, description="H7: слой 18 vs слой 12.")


class BestDetectionRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    set: str = Field(description="Концепт.")
    family: str = Field(description="Семейство: sae, dense или text.")
    model: str = Field(description="Имя метода.")
    layer: int = Field(description="Слой, -1 для текстового baseline.")
    agg: str = Field(description="Агрегация активаций.")
    C: float | None = Field(default=None, description="Гиперпараметр логрега.")
    top_k: float | None = Field(default=None, description="Число отобранных признаков, если есть.")
    val_roc_auc: float = Field(description="ROC-AUC на validation.")
    val_f1: float = Field(description="F1 на validation.")
    test_roc_auc: float = Field(description="ROC-AUC на test.")
    test_f1: float = Field(description="F1 на test.")
    n_features_used: int | str | None = Field(default=None, description="Сколько признаков использовано.")


class MetricsResponse(BaseModel):
    model: str = Field(description="Модель CP3.")
    sae_release: str = Field(description="Релиз SAE.")
    focus: list[str] = Field(description="Концепты, по которым собраны метрики.")
    gaps: list[GapRow] = Field(description="Сравнение SAE с baseline по концептам.")
    hypotheses: HypothesesBlock = Field(description="Итоги гипотез CP3.")
    best_detection: list[BestDetectionRow] = Field(description="Лучшие detection-конфигурации.")


class CompareDetectionRow(BaseModel):
    family: str = Field(description="Семейство метода.")
    model: str = Field(description="Имя метода.")
    layer: int = Field(description="Слой.")
    agg: str = Field(description="Агрегация.")
    test_roc_auc: float = Field(description="Test ROC-AUC.")
    test_f1: float = Field(description="Test F1.")


class CompareSteerRow(BaseModel):
    layer: int = Field(description="Слой steering.")
    method: str = Field(description="Метод steering.")
    alpha: float = Field(description="Сила вмешательства.")
    mean_score: float = Field(description="Средний score концепта.")
    mean_rep: float = Field(description="Средний repetition.")
    mean_ttr: float = Field(description="Средний TTR.")


class CompareResponse(BaseModel):
    concept: str = Field(description="Концепт сравнения.")
    detection: list[CompareDetectionRow] = Field(description="Лучшие detection-методы CP3.")
    steering_alpha8: list[CompareSteerRow] = Field(description="Steering при alpha=8.")


class ExperimentCreate(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"kind": "detect", "concept": "amazon", "text": "This product is bad and works worse."},
                {
                    "kind": "steer",
                    "concept": "amazon",
                    "prompt": "Write one short product review about a phone.",
                    "strength": 4.0,
                    "layer": 18,
                    "mode": "amplify",
                },
            ]
        }
    )

    kind: Literal["detect", "steer"] = Field(description="Тип запуска: detect или steer.")
    concept: ConceptName = Field(description="Концепт: amazon или refusal.")
    text: str | None = Field(default=None, min_length=1, max_length=4000, description="Обязателен для detect.")
    prompt: str | None = Field(default=None, min_length=1, max_length=4000, description="Обязателен для steer.")
    strength: float | None = Field(default=None, ge=0.0, le=MAX_STRENGTH, description="Обязателен для steer.")
    layer: int | None = Field(default=None, description="Обязателен для steer: 6, 12 или 18.")
    mode: Literal["amplify", "suppress"] = Field(default="amplify", description="Режим steer.")

    @model_validator(mode="after")
    def check_kind_fields(self):
        if self.kind == "detect" and not self.text:
            raise ValueError("detect requires text")
        if self.kind == "steer":
            if not self.prompt:
                raise ValueError("steer requires prompt")
            if self.strength is None:
                raise ValueError("steer requires strength")
            if self.layer is None:
                raise ValueError("steer requires layer")
        return self
