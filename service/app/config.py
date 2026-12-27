from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.profiles import ModelProfile, get_profile


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True
    )

    database_url: str = "sqlite:///./causalsae_api.db"
    jwt_secret: str = Field(min_length=32, repr=False)
    jwt_expire_minutes: int = Field(default=60, gt=0)
    jwt_algorithm: str = "HS256"

    demo_username: str = "demo"
    demo_password: str = Field(min_length=1, repr=False)
    viewer_username: str = "viewer"
    viewer_password: str = Field(min_length=1, repr=False)

    causalsae_root: Path = Path("..")
    active_model: str = "qwen"
    device: str = "cpu"
    model_load: bool = True
    max_length: int = 256
    max_new_tokens: int = 40
    seed: int = 42

    @field_validator("demo_password", "viewer_password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        if not value.strip() or len(value.encode("utf-8")) > 72:
            raise ValueError("Provide a non-blank password of at most 72 UTF-8 bytes for bcrypt")
        return value

    @model_validator(mode="after")
    def distinct_users(self) -> "Settings":
        if self.demo_username == self.viewer_username:
            raise ValueError("DEMO_USERNAME and VIEWER_USERNAME must differ")
        return self

    @property
    def profile(self) -> ModelProfile:
        return get_profile(self.active_model)

    @property
    def model_name(self) -> str:
        return self.profile.model_name

    @property
    def sae_release(self) -> str:
        return self.profile.sae_release

    @property
    def sae_id_template(self) -> str:
        return self.profile.sae_id_template

    @property
    def layers(self) -> tuple[int, ...]:
        return self.profile.layers

    @property
    def cache_name(self) -> str:
        return self.profile.cache_name

    @property
    def reports_dir(self) -> Path:
        return self.causalsae_root / "reports"

    @property
    def prompts_dir(self) -> Path:
        return self.causalsae_root / "data" / "prompts"

    @property
    def cache_root(self) -> Path:
        return self.causalsae_root / "data" / "cache" / "activations" / self.cache_name


@lru_cache
def get_settings() -> Settings:
    return Settings()
