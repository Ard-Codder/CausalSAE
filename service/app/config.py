from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from app.profiles import ModelProfile, get_profile


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "sqlite:///./causalsae_api.db"
    jwt_secret: str = "change-me-to-a-long-random-string"
    jwt_expire_minutes: int = 60
    jwt_algorithm: str = "HS256"

    demo_username: str = "demo"
    demo_password: str = "demo-pass"
    viewer_username: str = "viewer"
    viewer_password: str = "viewer-pass"

    causalsae_root: Path = Path("..")
    active_model: str = "qwen"
    device: str = "cpu"
    model_load: bool = True
    max_length: int = 256
    max_new_tokens: int = 40
    seed: int = 42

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
