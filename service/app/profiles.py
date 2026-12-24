from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    id: str
    model_name: str
    sae_release: str
    sae_id_template: str
    layers: tuple[int, ...]
    cache_name: str
    sae_backend: str
    sae_revision: str | None
    best_layers: dict[str, int]
    description: str


PROFILES: dict[str, ModelProfile] = {
    "qwen": ModelProfile(
        id="qwen",
        model_name="Qwen/Qwen3.5-2B-Base",
        sae_release="qwen-scope-3.5-2b-base-w32k-l100",
        sae_id_template="layer{layer}",
        layers=(6, 12, 18),
        cache_name="qwen35_cp3",
        sae_backend="sae_lens",
        sae_revision=None,
        best_layers={"amazon": 18, "refusal": 12},
        description="Qwen3.5-2B-Base + Qwen-Scope L0_100",
    ),
}


def get_profile(profile_id: str) -> ModelProfile:
    key = (profile_id or "qwen").strip().lower()
    if key not in PROFILES:
        raise KeyError(profile_id)
    return PROFILES[key]
