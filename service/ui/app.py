import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="CausalSAE Demo",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;800&family=IBM+Plex+Sans:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.stApp {
  background:
    radial-gradient(1200px 500px at 10% -10%, rgba(45, 212, 191, 0.16), transparent 55%),
    radial-gradient(900px 400px at 100% 0%, rgba(251, 191, 36, 0.10), transparent 50%),
    #0b1220;
  color: #e8eef7;
}
h1, h2, h3 { font-family: 'Manrope', sans-serif !important; letter-spacing: -0.03em; }
.hero {
  padding: 1.2rem 1.4rem;
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 18px;
  background: linear-gradient(180deg, rgba(15, 23, 42, 0.92), rgba(15, 23, 42, 0.72));
  margin-bottom: 1rem;
}
.hero h1 { margin: 0; font-size: 2rem; color: #f8fafc; }
.hero p { margin: 0.35rem 0 0; color: #94a3b8; }
.badge {
  display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
  font-size: 0.78rem; font-weight: 600; margin-right: 0.4rem;
}
.ok { background: rgba(45, 212, 191, 0.16); color: #5eead4; }
.wait { background: rgba(251, 191, 36, 0.16); color: #fbbf24; }
.card {
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: 16px;
  padding: 1rem 1.1rem;
  background: rgba(15, 23, 42, 0.78);
  min-height: 110px;
}
.card .k { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; }
.card .v { color: #f8fafc; font-size: 1.7rem; font-weight: 800; font-family: Manrope, sans-serif; }
div[data-testid="stSidebar"] {
  background: #0a101c;
  border-right: 1px solid rgba(148, 163, 184, 0.12);
}
.stButton>button {
  background: linear-gradient(90deg, #14b8a6, #0f766e);
  color: white; border: 0; border-radius: 12px; font-weight: 700;
  height: 2.8rem;
}
.stButton>button:hover { filter: brightness(1.08); }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


def api_get(path: str, **params):
    with httpx.Client(timeout=30.0) as client:
        r = client.get(f"{API_URL}{path}", params=params)
        r.raise_for_status()
        return r.json()


def api_post(path: str, payload: dict, timeout: float = 180.0, token: str | None = None):
    headers = {"Authorization": f"Bearer {token}"} if token else None
    with httpx.Client(timeout=timeout) as client:
        r = client.post(f"{API_URL}{path}", json=payload, headers=headers)
        if r.status_code == 401 and token:
            st.session_state.pop("admin_token", None)
            st.session_state.steer_result = {"error": "Войдите заново для запуска Steering."}
            st.rerun()
        if r.status_code >= 400:
            raise RuntimeError(f"{r.status_code}: {r.text}")
        return r.json()


health = {"model_ready": False, "detail": "API недоступен", "device": "?", "profile": "qwen"}
info = {"model": "Qwen/Qwen3.5-2B-Base", "profile": "qwen"}
models = {"active": "qwen", "items": []}
try:
    health = api_get("/health")
    info = api_get("/info")
    models = api_get("/models")
except Exception as exc:
    health = {"model_ready": False, "detail": str(exc), "device": "?", "profile": "qwen"}

active_profile = models.get("active") or health.get("profile") or "qwen"
active_item = next((row for row in models.get("items") or [] if row.get("id") == active_profile), None)
active_layers = list((active_item or {}).get("layers") or [6, 12, 18])
model_title = info.get("model") or (active_item or {}).get("model_name") or "Qwen/Qwen3.5-2B-Base"

st.markdown(
    f"""
<div class="hero">
  <h1>CausalSAE demo</h1>
  <p>Детекция концепта и steering {model_title} через SAE. Ползунок задаёт силу вмешательства α.</p>
</div>
""",
    unsafe_allow_html=True,
)

badge = "ok" if health.get("model_ready") else "wait"
label = "модель готова" if health.get("model_ready") else "модель загружается"
st.markdown(
    f'<span class="badge {badge}">{label}</span>'
    f'<span class="badge wait">{health.get("device", "?")}</span>'
    f'<span class="badge wait">{active_profile}</span>'
    f'<span style="color:#94a3b8">{health.get("detail") or ""}</span>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Параметры")
    if active_item:
        st.caption(active_item.get("description") or active_item.get("model_name"))
        if not active_item.get("cache_ready", False):
            st.warning(
                f"Кэш `{active_item.get('cache_name')}` не готов. "
                "Detect/steer вернут 503, пока кэш не появится."
            )
    concept = st.selectbox("Концепт", ["amazon", "refusal"], index=0)
    default_layer = 18 if concept == "amazon" else 12
    layer_index = active_layers.index(default_layer) if default_layer in active_layers else 0
    layer = st.selectbox("Слой", active_layers, index=layer_index)
    mode = st.radio("Режим", ["amplify", "suppress"], horizontal=True)
    strength = st.slider("Сила вмешательства α", min_value=0.0, max_value=16.0, value=4.0, step=0.5)
    st.caption("0 — без сдвига residual. 16 — верхняя граница сервиса.")
    prompt = st.text_area(
        "Промпт для steering",
        value="Write one short product review about a phone.",
        height=110,
    )
    text = st.text_area(
        "Текст для detection",
        value="This product is great and works well.",
        height=90,
    )
    do_detect = st.button("Detect", use_container_width=True)
    st.markdown("### Доступ к Steering")
    if "admin_token" in st.session_state:
        if st.button("Выйти"):
            del st.session_state.admin_token
            st.rerun()
    else:
        with st.form("login", clear_on_submit=True):
            username = st.text_input("Логин", value="demo")
            password = st.text_input("Пароль", type="password")
            if st.form_submit_button("Войти"):
                try:
                    login = api_post("/auth/login", {"username": username, "password": password})
                    if login["role"] == "admin":
                        st.session_state.admin_token = login["access_token"]
                        st.rerun()
                    else:
                        st.warning("Для Steering нужна роль admin.")
                except (httpx.HTTPError, RuntimeError):
                    st.error("Не удалось войти. Проверьте логин, пароль и доступность API.")
    do_steer = st.button("Steer", disabled="admin_token" not in st.session_state, use_container_width=True)

left, right = st.columns([1.15, 1], gap="large")

if "detect_result" not in st.session_state:
    st.session_state.detect_result = None
if "steer_result" not in st.session_state:
    st.session_state.steer_result = None

if do_detect:
    try:
        st.session_state.detect_result = api_post("/detect", {"text": text, "concept": concept})
    except Exception as exc:
        st.session_state.detect_result = {"error": str(exc)}

if do_steer:
    try:
        st.session_state.steer_result = api_post(
            "/steer",
            {
                "prompt": prompt,
                "concept": concept,
                "strength": float(strength),
                "layer": int(layer),
                "mode": mode,
            },
            timeout=240.0,
            token=st.session_state.admin_token,
        )
    except Exception as exc:
        st.session_state.steer_result = {"error": str(exc)}

with left:
    st.markdown("### Steering")
    res = st.session_state.steer_result
    if not res:
        st.info("Выберите α и нажмите Steer.")
    elif "error" in res:
        st.error(res["error"])
    else:
        m = res["metrics"]
        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="card"><div class="k">clf-score</div><div class="v">{m["clf_score"]:.3f}</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="card"><div class="k">TTR</div><div class="v">{m["ttr"]:.3f}</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="card"><div class="k">repetition</div><div class="v">{m["repetition"]:.3f}</div></div>', unsafe_allow_html=True)
        st.markdown("#### Completion")
        st.write(res["completion"])
        st.caption(f"features: {res['applied_features']} · layer {res['layer']} · {res['mode']} · α={res['strength']}")

with right:
    st.markdown("### Detection")
    det = st.session_state.detect_result
    if not det:
        st.info("Нажмите Detect, чтобы увидеть вероятность концепта.")
    elif "error" in det:
        st.error(det["error"])
    else:
        prob = float(det["probability"])
        confidence = prob if det["label"] in {"positive", "harmful"} else 1.0 - prob
        st.markdown(
            f'<div class="card"><div class="k">{det["label"]}</div><div class="v">{confidence:.3f}</div></div>',
            unsafe_allow_html=True,
        )
        st.caption(f"P(positive/harmful) = {prob:.3f}")
        feats = pd.DataFrame(det.get("top_features") or [])
        if not feats.empty:
            st.dataframe(feats, width="stretch", hide_index=True)

st.markdown("### Сравнение методов CP3")
try:
    cmp = api_get("/models/compare", concept=concept)
    dcol, scol = st.columns(2)
    with dcol:
        st.caption("Detection best-by-family")
        st.dataframe(pd.DataFrame(cmp["detection"]), width="stretch", hide_index=True)
    with scol:
        st.caption("Steering @ α=8")
        st.dataframe(pd.DataFrame(cmp["steering_alpha8"]), width="stretch", hide_index=True)
except Exception as exc:
    st.warning(f"Не удалось загрузить сравнение: {exc}")
