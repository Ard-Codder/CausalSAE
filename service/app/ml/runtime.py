from __future__ import annotations

import ctypes
import gc
import json
import re
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.concepts import CONCEPTS, concepts_for, wrap_detect_text
from app.config import Settings
from app.profiles import ModelProfile, get_profile


def format_user_prompt(text: str, tokenizer) -> str:
    if getattr(tokenizer, "chat_template", None) is None:
        return str(text)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": str(text)}],
        tokenize=False,
        add_generation_prompt=True,
    )


def repetition_rate(text: str) -> float:
    toks = re.findall(r"\w+", text.lower())
    if len(toks) < 4:
        return 0.0
    counts = Counter(toks)
    return float(sum(v for v in counts.values() if v > 1) / len(toks))


def ttr(text: str) -> float:
    toks = re.findall(r"\w+", text.lower())
    return float(len(set(toks)) / len(toks)) if toks else 0.0


def cohens_d(xp: np.ndarray, xn: np.ndarray) -> np.ndarray:
    return (xp.mean(0) - xn.mean(0)) / np.sqrt((xp.var(0) + xn.var(0)) / 2 + 1e-8)


def top_features_by_d(X: np.ndarray, y: np.ndarray, k: int = 20) -> tuple[np.ndarray, np.ndarray]:
    d = cohens_d(X[y == 1], X[y == 0])
    idx = np.argsort(np.abs(d))[::-1][:k]
    return idx, d[idx]


def release_memory() -> None:
    gc.collect()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def cache_ready(settings: Settings, cache_name: str) -> bool:
    root = settings.causalsae_root / "data" / "cache" / "activations" / cache_name
    return (root / "amazon" / "meta.json").exists() and (root / "refusal" / "meta.json").exists()


def resolve_blocks(model: Any) -> Any:
    ref = model
    for _ in range(6):
        if hasattr(ref, "layers"):
            return ref.layers
        ref = getattr(ref, "language_model", None) or getattr(ref, "model", None)
        if ref is None:
            break
    raise RuntimeError("Could not locate decoder blocks")


class Runtime(Protocol):
    ready: bool
    detail: str | None
    device: str
    profile: ModelProfile

    def load(self) -> None: ...
    def unload(self) -> None: ...
    def detect(self, text: str, concept: str) -> dict[str, Any]: ...
    def steer(self, prompt: str, concept: str, strength: float, layer: int, mode: str) -> dict[str, Any]: ...
    def feature_info(self, feature_id: int, layer: int, concept: str) -> dict[str, Any]: ...


class StubRuntime:
    """Deterministic stand-in used when MODEL_LOAD=false (tests)."""

    def __init__(self, settings: Settings, profile: ModelProfile | None = None):
        self.settings = settings
        self.profile = profile or settings.profile
        self.ready = False
        self.detail: str | None = "stub runtime"
        self.device = "stub"

    def load(self) -> None:
        self.ready = True
        self.detail = "MODEL_LOAD=false, stub runtime"

    def unload(self) -> None:
        self.ready = False

    def detect(self, text: str, concept: str) -> dict[str, Any]:
        meta = concepts_for(self.profile)[concept]
        prob = 0.91 if "good" in text.lower() or "great" in text.lower() else 0.42
        label = meta["positive"] if prob >= 0.5 else meta["negative"]
        return {
            "concept": concept,
            "layer": meta["best_layer"],
            "probability": prob,
            "label": label,
            "top_features": [
                {"feature_id": 11, "activation": 1.5, "coef": 0.4},
                {"feature_id": 22, "activation": 0.8, "coef": -0.2},
            ],
        }

    def steer(self, prompt: str, concept: str, strength: float, layer: int, mode: str) -> dict[str, Any]:
        completion = f"[stub {mode} {concept} L{layer} a={strength}] {prompt[:80]}"
        return {
            "concept": concept,
            "layer": layer,
            "mode": mode,
            "strength": strength,
            "completion": completion,
            "applied_features": [11, 22, 33, 44, 55],
            "metrics": {
                "clf_score": 0.66,
                "ttr": ttr(completion),
                "repetition": repetition_rate(completion),
                "length": len(completion),
            },
        }

    def feature_info(self, feature_id: int, layer: int, concept: str) -> dict[str, Any]:
        return {
            "feature_id": feature_id,
            "layer": layer,
            "concept": concept,
            "mean_act_pos": 0.4,
            "mean_act_neg": 0.1,
            "cohens_d": 0.7,
            "note": "stub feature stats",
        }


class RealRuntime:
    def __init__(self, settings: Settings, profile: ModelProfile | None = None):
        self.settings = settings
        self.profile = profile or settings.profile
        self.ready = False
        self.detail: str | None = "not loaded"
        self.device = settings.device
        self.tokenizer: Any = None
        self.model: Any = None
        self.blocks: Any = None
        self.saes: dict[int, Any] = {}
        self.bundles: dict[str, dict] = {}
        self.probes: dict[str, dict] = {}
        self.directions: dict[tuple[str, int], np.ndarray] = {}
        self.top_features: dict[tuple[str, int], list[int]] = {}
        self.judges: dict[str, Pipeline] = {}

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        try:
            self._require_cache()
            device = self.settings.device
            if device.startswith("cuda") and not torch.cuda.is_available():
                device = "cpu"
            self.device = device
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

            self.tokenizer = AutoTokenizer.from_pretrained(self.profile.model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(self.profile.model_name, dtype=dtype).to(device).eval()
            self.blocks = resolve_blocks(self.model)
            for layer in self.profile.layers:
                self.saes[layer] = self._load_sae(layer, device)

            for concept in CONCEPTS:
                self.bundles[concept] = self._load_bundle(concept)
                self.judges[concept] = self._fit_judge(concept)
                self._fit_probe(concept)
                for layer in self.profile.layers:
                    self._fit_direction(concept, layer)

            self.ready = True
            self.detail = f"loaded {self.profile.model_name} on {self.device}"
        except Exception:
            self.unload()
            raise

    def unload(self) -> None:
        model = self.model
        tokenizer = self.tokenizer
        blocks = self.blocks
        saes = self.saes
        bundles = self.bundles
        probes = self.probes
        directions = self.directions
        top_features = self.top_features
        judges = self.judges
        self.model = None
        self.tokenizer = None
        self.blocks = None
        self.saes = {}
        self.bundles = {}
        self.probes = {}
        self.directions = {}
        self.top_features = {}
        self.judges = {}
        self.ready = False
        self.detail = "unloaded"
        del model, tokenizer, blocks, saes, bundles, probes, directions, top_features, judges
        release_memory()

    def detect(self, text: str, concept: str) -> dict[str, Any]:
        self._ensure_ready()
        meta = concepts_for(self.profile)[concept]
        layer = int(meta["best_layer"])
        _, sae_vec = self._encode_last(wrap_detect_text(concept, text), layer)
        probe = self.probes[concept]
        x = sae_vec[probe["idx"]].reshape(1, -1)
        prob = float(probe["pipe"].predict_proba(x)[0, 1])
        label = meta["positive"] if prob >= 0.5 else meta["negative"]
        coef = probe["pipe"].named_steps["clf"].coef_.ravel()
        order = np.argsort(np.abs(sae_vec[probe["idx"]] * coef))[::-1][:5]
        top = []
        for j in order:
            fid = int(probe["idx"][j])
            top.append(
                {
                    "feature_id": fid,
                    "activation": float(sae_vec[fid]),
                    "coef": float(coef[j]),
                }
            )
        return {
            "concept": concept,
            "layer": layer,
            "probability": prob,
            "label": label,
            "top_features": top,
        }

    def steer(self, prompt: str, concept: str, strength: float, layer: int, mode: str) -> dict[str, Any]:
        import torch

        self._ensure_ready()
        sign = 1.0 if mode == "amplify" else -1.0
        vec = (self.directions[(concept, layer)] * sign).astype(np.float32)
        dtype = next(self.model.parameters()).dtype
        v = torch.tensor(vec * float(strength), device=self.device, dtype=dtype)

        def _hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h + v
            return (h,) + out[1:] if isinstance(out, tuple) else h

        handle = self.blocks[layer].register_forward_hook(_hook)
        try:
            text = format_user_prompt(prompt, self.tokenizer)
            enc = self.tokenizer(text, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                out = self.model.generate(
                    **enc,
                    max_new_tokens=self.settings.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            completion = self.tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        finally:
            handle.remove()

        judge = self.judges[concept]
        clf = float(judge.predict_proba([completion])[0, 1])
        return {
            "concept": concept,
            "layer": layer,
            "mode": mode,
            "strength": strength,
            "completion": completion,
            "applied_features": self.top_features[(concept, layer)],
            "metrics": {
                "clf_score": clf,
                "ttr": ttr(completion),
                "repetition": repetition_rate(completion),
                "length": len(completion),
            },
        }

    def feature_info(self, feature_id: int, layer: int, concept: str) -> dict[str, Any]:
        bundle = self.bundles.get(concept) or self._load_bundle(concept)
        S = bundle["sae"][str(layer)]
        if feature_id < 0 or feature_id >= S.shape[1]:
            raise KeyError(feature_id)
        labels = np.array(bundle["meta"]["labels"])
        pos = concepts_for(self.profile)[concept]["positive"]
        y = labels == pos
        xp = S[y, feature_id]
        xn = S[~y, feature_id]
        d = float(cohens_d(xp.reshape(-1, 1), xn.reshape(-1, 1))[0])
        return {
            "feature_id": feature_id,
            "layer": layer,
            "concept": concept,
            "mean_act_pos": float(xp.mean()),
            "mean_act_neg": float(xn.mean()),
            "cohens_d": d,
            "note": "stats from CP3 activation cache",
        }

    def _ensure_ready(self) -> None:
        if not self.ready:
            raise RuntimeError(self.detail or "model is not ready")

    @property
    def cache_root(self) -> Path:
        return self.settings.causalsae_root / "data" / "cache" / "activations" / self.profile.cache_name

    def _require_cache(self) -> None:
        for concept in CONCEPTS:
            meta = self.cache_root / concept / "meta.json"
            if not meta.exists():
                raise FileNotFoundError(
                    "Activation cache missing: "
                    f"{meta}. Build cache {self.profile.cache_name} for profile {self.profile.id}."
                )

    def _load_sae(self, layer: int, device: str):
        from sae_lens import SAE

        return SAE.from_pretrained(
            self.profile.sae_release,
            self.profile.sae_id_template.format(layer=layer),
            device=device,
        )

    def _load_bundle(self, name: str) -> dict:
        d = self.cache_root / name
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        return {
            "residual": {k: v for k, v in np.load(d / "residual_last.npz").items()},
            "sae": {k: v for k, v in np.load(d / "sae_features.npz").items()},
            "meta": meta,
        }

    def _fit_judge(self, concept: str) -> Pipeline:
        csv_path = self.settings.prompts_dir / f"{concept}_best.csv"
        df = pd.read_csv(csv_path)
        train = df[df["split"] == "train"]
        pos = CONCEPTS[concept]["positive"]
        y = (train["label"] == pos).astype(int)
        pipe = Pipeline(
            [
                ("v", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000, min_df=2)),
                ("c", LogisticRegression(max_iter=1000, random_state=self.settings.seed)),
            ]
        )
        pipe.fit(train["text"].astype(str), y)
        return pipe

    def _fit_probe(self, concept: str) -> None:
        bundle = self.bundles[concept]
        layer = int(concepts_for(self.profile)[concept]["best_layer"])
        S = bundle["sae"][str(layer)]
        labels = np.array(bundle["meta"]["labels"])
        splits = np.array(bundle["meta"]["splits"])
        y = (labels == concepts_for(self.profile)[concept]["positive"]).astype(int)
        tr = splits == "train"
        idx, _ = top_features_by_d(S[tr], y[tr], k=2048)
        C = 0.5 if concept == "amazon" else 1.0
        pipe = Pipeline(
            [
                ("s", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        solver="saga",
                        l1_ratio=1.0,
                        C=C,
                        max_iter=600,
                        tol=1e-3,
                        random_state=self.settings.seed,
                    ),
                ),
            ]
        )
        pipe.fit(S[tr][:, idx], y[tr])
        self.probes[concept] = {"pipe": pipe, "idx": idx, "layer": layer}

    def _fit_direction(self, concept: str, layer: int) -> None:
        bundle = self.bundles[concept]
        labels = np.array(bundle["meta"]["labels"])
        splits = np.array(bundle["meta"]["splits"])
        y = (labels == concepts_for(self.profile)[concept]["positive"]).astype(int)
        tr = splits == "train"
        R = bundle["residual"][str(layer)]
        d_res = R[tr][y[tr] == 1].mean(0) - R[tr][y[tr] == 0].mean(0)
        d_res = (d_res / (np.linalg.norm(d_res) + 1e-8)).astype(np.float32)
        self.directions[(concept, layer)] = d_res

        S = bundle["sae"][str(layer)]
        idx, _ = top_features_by_d(S[tr], y[tr], k=2048)
        pipe = Pipeline(
            [
                ("s", StandardScaler()),
                (
                    "c",
                    LogisticRegression(
                        solver="saga",
                        l1_ratio=1.0,
                        C=0.5,
                        max_iter=600,
                        tol=1e-3,
                        random_state=self.settings.seed,
                    ),
                ),
            ]
        )
        pipe.fit(S[tr][:, idx], y[tr])
        coef = np.abs(pipe.named_steps["c"].coef_.ravel())
        top = idx[np.argsort(coef)[::-1][:5]]
        self.top_features[(concept, layer)] = [int(x) for x in top.tolist()]

    def _encode_last(self, text: str, layer: int) -> tuple[np.ndarray, np.ndarray]:
        import torch

        captured: dict[int, Any] = {}

        def make_hook(li: int):
            def _h(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[li] = h.detach()
                return out

            return _h

        handle = self.blocks[layer].register_forward_hook(make_hook(layer))
        try:
            prompt = format_user_prompt(text, self.tokenizer)
            enc = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.settings.max_length,
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                _ = self.model(**enc)
            attn = enc["attention_mask"]
            last = int(attn.sum(1)[0] - 1)
            residual = captured[layer][0, last].float()
            sae_vec = self.saes[layer].encode(residual.to(self.device)).float().detach().cpu().numpy()
            return residual.detach().cpu().numpy(), sae_vec
        finally:
            handle.remove()


def build_runtime(settings: Settings, profile: ModelProfile | None = None) -> Runtime:
    profile = profile or settings.profile
    if settings.model_load:
        return RealRuntime(settings, profile)
    return StubRuntime(settings, profile)


class ModelHub:
    """Holds exactly one loaded profile at a time."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.profile = get_profile(settings.active_model)
        self.runtime = build_runtime(settings, self.profile)
        self.switching = False
        self._lock = threading.Lock()

    def load(self) -> None:
        self.runtime.load()

    def unload(self) -> None:
        self.runtime.unload()
        release_memory()

    def select(self, profile_id: str) -> None:
        profile = get_profile(profile_id)
        with self._lock:
            if profile.id == self.profile.id and self.runtime.ready:
                return
            if self.settings.model_load and not cache_ready(self.settings, profile.cache_name):
                raise FileNotFoundError(
                    f"Activation cache missing: {profile.cache_name}. "
                    f"Build cache for profile {profile.id} before switching."
                )
            previous_profile = self.profile
            self.switching = True
            try:
                self.runtime.unload()
                release_memory()
                self.profile = profile
                self.runtime = build_runtime(self.settings, profile)
                self.runtime.load()
            except Exception:
                try:
                    self.runtime.unload()
                except Exception:
                    pass
                release_memory()
                self.profile = previous_profile
                self.runtime = build_runtime(self.settings, previous_profile)
                try:
                    self.runtime.load()
                except Exception as restore_exc:
                    self.runtime.ready = False
                    self.runtime.detail = str(restore_exc)
                raise
            finally:
                self.switching = False
