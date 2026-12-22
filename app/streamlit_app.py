"""Ứng dụng web Văn Lục: Phân loại đa nhãn thể loại truyện tiếng Việt."""

from __future__ import annotations

import html
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _is_running_in_streamlit() -> bool:
    """Kiểm tra script có đang chạy bên trong Streamlit runtime hay không."""
    if "streamlit" not in sys.modules:
        return False

    try:
        from streamlit.runtime import exists as st_runtime_exists

        if st_runtime_exists():
            return True
    except Exception:
        pass

    for module_name in (
        "streamlit.runtime.scriptrunner",
        "streamlit.runtime.scriptrunner_utils.script_run_context",
    ):
        try:
            mod = __import__(module_name, fromlist=["get_script_run_ctx"])
            get_ctx = getattr(mod, "get_script_run_ctx", None)
            if callable(get_ctx) and get_ctx() is not None:
                return True
        except Exception:
            continue

    return False


def _resolve_python_executable() -> str:
    """Chọn Python hiện tại nếu đủ thư viện, ngược lại ưu tiên .venv của dự án."""
    required_modules = ("streamlit", "sklearn", "torch", "underthesea")
    if all(importlib.util.find_spec(mod) is not None for mod in required_modules):
        return sys.executable

    for candidate in (
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
    ):
        if candidate.is_file():
            return str(candidate)

    return sys.executable


def _patch_python_397_streamlit_compat() -> None:
    """Khắc phục lỗi Python 3.9.7 typing.Protocol (bpo-45121) cho Streamlit và Tornado."""
    if sys.version_info[:3] != (3, 9, 7):
        return

    import inspect
    import typing

    if not getattr(typing, "_bpo_45121_patched", False):
        orig_no_init = getattr(typing, "_no_init", None)
        protocol_cls = getattr(typing, "Protocol", None)
        if orig_no_init is not None and protocol_cls is not None:
            def _no_init_or_replace_init(self: object, *args: object, **kwargs: object) -> None:
                cls = type(self)
                if getattr(cls, "_is_protocol", False):
                    raise TypeError("Protocols cannot be instantiated")
                if cls.__init__ is not _no_init_or_replace_init:
                    return
                for base in cls.__mro__:
                    init = base.__dict__.get("__init__", _no_init_or_replace_init)
                    if init is not _no_init_or_replace_init and init is not orig_no_init:
                        cls.__init__ = init  # type: ignore[misc]
                        break
                else:
                    cls.__init__ = object.__init__  # type: ignore[misc]
                cls.__init__(self, *args, **kwargs)  # type: ignore[misc]

            def _walk_subclasses(base: type) -> list[type]:
                found: list[type] = []
                for sub in base.__subclasses__():
                    found.append(sub)
                    found.extend(_walk_subclasses(sub))
                return found

            typing._no_init = _no_init_or_replace_init  # type: ignore[attr-defined]
            for sub in _walk_subclasses(protocol_cls):
                if sub.__dict__.get("__init__") is orig_no_init:
                    sub.__init__ = _no_init_or_replace_init  # type: ignore[misc]

            orig_init_subclass = protocol_cls.__init_subclass__.__func__

            @classmethod  # type: ignore[misc]
            def _patched_init_subclass(cls: type, *args: object, **kwargs: object) -> None:
                had_own_init = "__init__" in cls.__dict__
                orig_init_subclass(cls, *args, **kwargs)
                if getattr(cls, "_is_protocol", False):
                    if cls.__dict__.get("__init__") is orig_no_init:
                        cls.__init__ = _no_init_or_replace_init  # type: ignore[misc]
                elif not had_own_init and "__init__" in cls.__dict__:
                    delattr(cls, "__init__")

            protocol_cls.__init_subclass__ = _patched_init_subclass  # type: ignore[assignment]
            typing._bpo_45121_patched = True  # type: ignore[attr-defined]

    from streamlit.runtime.state.session_state import SessionStateStatProvider

    if len(inspect.signature(SessionStateStatProvider).parameters) == 0:
        def _stat_provider_init(self: object, _session_mgr: object) -> None:
            setattr(self, "_session_mgr", _session_mgr)

        SessionStateStatProvider.__init__ = _stat_provider_init  # type: ignore[method-assign]


def _launch_streamlit() -> int:
    """Tự động khởi chạy `streamlit run` khi thực thi trực tiếp file Python."""
    python_exe = _resolve_python_executable()
    if Path(python_exe).resolve() != Path(sys.executable).resolve():
        if os.environ.get("WEBNOVEL_STREAMLIT_REEXEC") == "1":
            print(
                "Không thể chuyển sang môi trường `.venv` để khởi chạy Streamlit.\n"
                "Vui lòng chạy trực tiếp bằng: .\\.venv\\Scripts\\python.exe app/streamlit_app.py",
                file=sys.stderr,
            )
            return 1

        env = os.environ.copy()
        env["WEBNOVEL_STREAMLIT_REEXEC"] = "1"
        cmd = [python_exe, str(Path(__file__).resolve()), *sys.argv[1:]]
        try:
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
            return proc.returncode
        except KeyboardInterrupt:
            return 0

    if importlib.util.find_spec("streamlit") is None:
        print(
            "Không tìm thấy thư viện `streamlit` trong môi trường Python hiện tại.\n"
            "Vui lòng kích hoạt `.venv` hoặc chạy: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    _patch_python_397_streamlit_compat()
    os.chdir(str(ROOT))
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]

    from streamlit.web import cli as stcli

    try:
        stcli.main(prog_name="streamlit")
        return 0
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 0
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__" and not _is_running_in_streamlit():
    raise SystemExit(_launch_streamlit())

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_THRESHOLD,
    EXPERIMENTS_CSV,
    FIGURES_DIR,
    GENRE_DISPLAY_NAMES,
    GENRE_LABELS,
    MODELS_DIR,
    STORIES_CSV,
    TABLES_DIR,
    TFIDF_VECTORIZER_PATH,
)
from src.crawl.url_fetcher import fetch_story_from_url
from src.features.bow_tfidf import load_tfidf_vectorizer
from src.models.ml_models import apply_thresholds, load_model, predict_probabilities
from src.models.mlp import load_mlp_checkpoint
from src.pipeline import run_pipeline
from src.preprocessing.tokenizer import load_stopwords, preprocess_text

MODEL_UI_META: dict[str, dict[str, str]] = {
    "linear_svm": {
        "name": "Linear SVM",
        "option": "Linear SVM",
        "exp_id": "TN2_linear_svm",
    },
    "logistic_regression": {
        "name": "Logistic Regression",
        "option": "Logistic Regression",
        "exp_id": "TN3_logistic_regression",
    },
    "mlp": {
        "name": "MLP",
        "option": "MLP",
        "exp_id": "TN4_mlp",
    },
    "multinomial_nb": {
        "name": "Multinomial Naive Bayes",
        "option": "Multinomial Naive Bayes",
        "exp_id": "TN1_multinomial_nb",
    },
}

SAMPLE_SUMMARIES: dict[str, str] = {
    "Tự nhập văn bản mới": "",
    "Mẫu 1 · Tiên hiệp / Huyền huyễn": (
        "Thiếu niên nghèo tình cờ nhặt được cổ ngọc ẩn chứa truyền thừa tu luyện trên núi cao, "
        "từng bước đột phá cảnh giới, chiến đấu với ma tộc và vượt qua thiên kiếp để bảo vệ tông môn."
    ),
    "Mẫu 2 · Ngôn tình / Cổ đại": (
        "Nàng là đích nữ phủ thừa tướng chịu nhiều uất ức, sau khi gả vào vương phủ đã dùng trí tuệ "
        "vượt qua chốn hậu viện hiểm ác và từng bước chinh phục trái tim vị vương gia lạnh lùng."
    ),
    "Mẫu 3 · Lịch sử / Quân sự": (
        "Giữa thời loạn thế cuối triều đại cũ, vị tướng trẻ tập hợp nghĩa quân dựng cờ khởi nghĩa, "
        "vận dụng binh pháp bày trận đẩy lùi quân xâm lược và ổn định triều chính."
    ),
    "Mẫu 4 · Xuyên không / Điền văn": (
        "Sau một tai nạn, nàng xuyên về vùng nông thôn nghèo khó thời cổ đại, trở thành trưởng tỷ "
        "của mấy đứa em nhỏ. Dựa vào kiến thức nông nghiệp và buôn bán, nàng khai khẩn ruộng đất, "
        "làm giàu nuôi gia đình và gây dựng cuộc sống bình yên nơi thôn dã."
    ),
}


def inject_literary_theme_css() -> None:
    """Áp dụng giao diện đọc truyện ấm (nền kem giấy, xanh navy và vàng đồng)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,600;6..72,700&display=swap');

        :root {
            --vl-bg: #FAF7F2;
            --vl-surface: #FFFFFF;
            --vl-tint: #F2ECE1;
            --vl-border: #E6DED0;
            --vl-navy: #1E3A5F;
            --vl-navy-soft: #EBF0F6;
            --vl-gold: #B8860B;
            --vl-gold-soft: #FBF4E4;
            --vl-ink: #1F2933;
            --vl-muted: #5C6672;
        }

        html, body, [class*="css"] {
            font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--vl-ink);
        }

        .stApp {
            background-color: var(--vl-bg);
        }

        [data-testid="stToolbar"] {
            visibility: hidden;
        }

        .block-container {
            max-width: 1180px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }

        .vl-hero {
            padding: 0.4rem 0 0.85rem 0;
            border-bottom: 1px solid var(--vl-border);
            margin-bottom: 1.1rem;
        }

        .vl-brand-row {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
        }

        .vl-source-note {
            background: var(--vl-tint);
            border: 1px solid var(--vl-border);
            border-radius: 8px;
            padding: 0.42rem 0.75rem;
            margin: 0.25rem 0 0.55rem 0;
            font-size: 0.84rem;
            color: var(--vl-ink);
        }

        .vl-source-note strong {
            color: var(--vl-navy);
        }

        .vl-web-tag {
            display: inline-block;
            background: var(--vl-surface);
            color: var(--vl-navy);
            border: 1px solid var(--vl-border);
            border-radius: 999px;
            padding: 0.16rem 0.62rem;
            font-size: 0.79rem;
            font-weight: 500;
            margin: 0.15rem 0.3rem 0.15rem 0;
        }

        .vl-web-tag.is-matched {
            background: var(--vl-gold-soft);
            color: #7A5404;
            border-color: #E9D8A6;
            font-weight: 600;
        }

        .vl-brand {
            font-family: 'Newsreader', Georgia, serif;
            font-size: 2.05rem;
            font-weight: 700;
            color: var(--vl-navy);
            letter-spacing: -0.01em;
            line-height: 1.15;
            margin: 0;
        }

        .vl-subtitle {
            color: var(--vl-muted);
            font-size: 0.96rem;
            margin-top: 0.3rem;
            margin-bottom: 0;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid var(--vl-border);
            margin-bottom: 1rem;
        }

        .stTabs [data-baseweb="tab"] {
            background: transparent;
            border-radius: 8px 8px 0 0;
            padding: 0.55rem 1.1rem;
            font-weight: 600;
            color: var(--vl-muted);
        }

        .stTabs [aria-selected="true"] {
            color: var(--vl-navy) !important;
            border-bottom: 2.5px solid var(--vl-gold) !important;
            background-color: rgba(242, 236, 225, 0.55);
        }

        .vl-section-head {
            font-family: 'Newsreader', Georgia, serif;
            font-size: 1.28rem;
            font-weight: 700;
            color: var(--vl-navy);
            margin: 0.1rem 0 0.65rem 0;
        }

        .vl-badge-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.4rem 0 0.9rem 0;
        }

        .vl-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: var(--vl-navy);
            color: #FFFFFF;
            border-radius: 999px;
            padding: 0.28rem 0.78rem;
            font-size: 0.84rem;
            font-weight: 600;
        }

        .vl-badge-fallback {
            background: #8A6204;
            color: #FFFFFF;
        }

        .vl-meta-pill {
            display: inline-block;
            background: var(--vl-tint);
            color: var(--vl-muted);
            border: 1px solid var(--vl-border);
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 500;
        }

        .vl-genre-card {
            background: var(--vl-surface);
            border: 1px solid var(--vl-border);
            border-left: 4px solid var(--vl-navy);
            border-radius: 10px;
            padding: 0.8rem 0.95rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 1px 3px rgba(30, 58, 95, 0.04);
        }

        .vl-genre-card.is-fallback {
            border-left-color: var(--vl-gold);
        }

        .vl-card-top {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }

        .vl-card-title {
            font-size: 1.0rem;
            font-weight: 700;
            color: var(--vl-navy);
        }

        .vl-card-prob {
            font-size: 0.92rem;
            font-weight: 700;
            color: var(--vl-ink);
            white-space: nowrap;
        }

        .vl-card-thresh {
            font-weight: 500;
            font-size: 0.8rem;
            color: var(--vl-muted);
        }

        .vl-prog-track {
            width: 100%;
            height: 6px;
            background: var(--vl-tint);
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.52rem;
        }

        .vl-prog-fill {
            height: 100%;
            background: linear-gradient(90deg, #1E3A5F 0%, #345F94 100%);
            border-radius: 999px;
        }

        .vl-genre-card.is-fallback .vl-prog-fill {
            background: linear-gradient(90deg, #B8860B 0%, #D4A12A 100%);
        }

        .vl-kw-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.32rem;
        }

        .vl-kw-label {
            font-size: 0.76rem;
            color: var(--vl-muted);
            margin-right: 0.15rem;
        }

        .vl-kw-chip {
            display: inline-block;
            background: var(--vl-gold-soft);
            color: #7A5404;
            border: 1px solid #EBDAB0;
            border-radius: 6px;
            padding: 0.12rem 0.48rem;
            font-size: 0.77rem;
            font-weight: 500;
        }

        .vl-kpi-box {
            background: var(--vl-surface);
            border: 1px solid var(--vl-border);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
        }

        .vl-kpi-label {
            font-size: 0.78rem;
            color: var(--vl-muted);
            font-weight: 500;
            margin-bottom: 0.18rem;
        }

        .vl-kpi-value {
            font-family: 'Newsreader', Georgia, serif;
            font-size: 1.45rem;
            font-weight: 700;
            color: var(--vl-navy);
            line-height: 1.15;
        }

        .vl-kpi-sub {
            font-size: 0.76rem;
            color: var(--vl-gold);
            font-weight: 600;
            margin-top: 0.15rem;
        }

        div[data-testid="stRadio"] > div[role="radiogroup"] {
            gap: 0.4rem;
        }

        div[data-testid="stRadio"] > div[role="radiogroup"] label {
            background: var(--vl-surface);
            border: 1px solid var(--vl-border);
            border-radius: 999px;
            padding: 0.22rem 0.78rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_stopwords() -> set[str]:
    return load_stopwords()


@st.cache_resource
def get_tfidf_vectorizer():
    if not TFIDF_VECTORIZER_PATH.exists():
        run_pipeline()
    return load_tfidf_vectorizer(TFIDF_VECTORIZER_PATH)


@st.cache_resource
def get_sklearn_model(model_key: str):
    if not (MODELS_DIR / f"{model_key}.pkl").exists():
        run_pipeline()
    return load_model(model_key, models_dir=MODELS_DIR)


@st.cache_resource
def get_torch_mlp_bundle():
    ckpt_path = MODELS_DIR / "mlp.pt"
    if not ckpt_path.exists():
        return None
    return load_mlp_checkpoint(ckpt_path, device="cpu")


@st.cache_data
def load_thresholds_map() -> dict[str, dict[str, float]]:
    merged: dict[str, dict[str, float]] = {}
    for fname in ["ml_thresholds.json", "dl_thresholds.json"]:
        path = MODELS_DIR / fname
        if path.exists():
            merged.update(json.loads(path.read_text(encoding="utf-8")))
    return merged


@st.cache_data
def load_dataset_csv(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8")


def get_thresholds_for_model(model_key: str, use_tuned: bool, fixed_threshold: float) -> np.ndarray:
    if not use_tuned:
        return np.full(len(GENRE_LABELS), fixed_threshold, dtype=np.float32)

    thresh_map = load_thresholds_map()
    if model_key == "mlp":
        if "TN4_mlp" in thresh_map:
            return np.array([float(thresh_map["TN4_mlp"][g]) for g in GENRE_LABELS], dtype=np.float32)
        bundle = get_torch_mlp_bundle()
        if bundle is not None and bundle.get("thresholds"):
            return np.array(bundle["thresholds"], dtype=np.float32)
    elif model_key in thresh_map:
        return np.array([float(thresh_map[model_key][g]) for g in GENRE_LABELS], dtype=np.float32)
    return np.full(len(GENRE_LABELS), fixed_threshold, dtype=np.float32)


def predict_story_probs(model_key: str, tokens: str) -> np.ndarray:
    """Tính xác suất 35 thể loại cho chuỗi tokens từ cùng không gian TF-IDF."""
    vectorizer = get_tfidf_vectorizer()
    features = vectorizer.transform([tokens])

    if model_key == "mlp":
        import torch

        bundle = get_torch_mlp_bundle()
        if bundle is not None:
            x_dense = features.toarray().astype(np.float32)
            with torch.no_grad():
                logits = bundle["model"](torch.from_numpy(x_dense))
                return torch.sigmoid(logits).cpu().numpy()[0]
        raise FileNotFoundError(
            "Chưa tìm thấy mô hình MLP (models/mlp.pt). Vui lòng chạy `python -m src.pipeline`."
        )

    model = get_sklearn_model(model_key)
    return predict_probabilities(model, features)[0]


def explain_story_keywords(
    model_key: str,
    tokens: str,
    label_indices: list[int],
    top_k: int = 5,
) -> dict[int, list[tuple[str, float]]]:
    """Trích Top-k từ khóa TF-IDF đóng góp dương nhiều nhất cho từng thể loại dự đoán."""
    if not label_indices:
        return {}

    vectorizer = get_tfidf_vectorizer()
    features = vectorizer.transform([tokens])
    nz_idx = features.indices
    nz_vals = features.data
    if len(nz_idx) == 0:
        return {idx: [] for idx in label_indices}

    feat_names = vectorizer.get_feature_names_out()
    explanations: dict[int, list[tuple[str, float]]] = {}

    if model_key == "mlp":
        import torch

        bundle = get_torch_mlp_bundle()
        if bundle is None:
            return {idx: [] for idx in label_indices}

        mlp_model = bundle["model"]
        mlp_model.eval()
        x_tensor = torch.from_numpy(features.toarray().astype(np.float32)).requires_grad_(True)
        logits = mlp_model(x_tensor)

        for pos, label_idx in enumerate(label_indices):
            grad = (
                torch.autograd.grad(
                    logits[0, label_idx],
                    x_tensor,
                    retain_graph=(pos < len(label_indices) - 1),
                )[0][0]
                .detach()
                .cpu()
                .numpy()
            )
            contrib = nz_vals * grad[nz_idx]
            explanations[label_idx] = _select_top_positive_keywords(feat_names, nz_idx, contrib, top_k)
        return explanations

    model = get_sklearn_model(model_key)
    estimators = getattr(model, "estimators_", [])
    for label_idx in label_indices:
        if label_idx >= len(estimators):
            explanations[label_idx] = []
            continue
        est = estimators[label_idx]
        if model_key == "logistic_regression":
            weights = est.coef_[0]
        elif model_key == "linear_svm":
            cal_coefs = [cal.estimator.coef_[0] for cal in est.calibrated_classifiers_]
            weights = np.mean(cal_coefs, axis=0)
        elif model_key == "multinomial_nb":
            weights = est.feature_log_prob_[1] - est.feature_log_prob_[0]
        else:
            explanations[label_idx] = []
            continue

        contrib = nz_vals * weights[nz_idx]
        explanations[label_idx] = _select_top_positive_keywords(feat_names, nz_idx, contrib, top_k)

    return explanations


def _select_top_positive_keywords(
    feat_names: np.ndarray,
    nz_idx: np.ndarray,
    contrib: np.ndarray,
    top_k: int,
) -> list[tuple[str, float]]:
    pos_mask = contrib > 0
    if not np.any(pos_mask):
        return []
    pos_indices = nz_idx[pos_mask]
    pos_scores = contrib[pos_mask]
    order = np.argsort(pos_scores)[::-1][:top_k]
    return [(str(feat_names[pos_indices[i]]).replace("_", " "), float(pos_scores[i])) for i in order]


def _render_prob_threshold_chart(chart_df: pd.DataFrame, height: int) -> None:
    """Biểu đồ thanh ngang xác suất kèm vạch mốc ngưỡng áp dụng từng thể loại."""
    if chart_df.empty:
        return

    try:
        import altair as alt

        y_enc = alt.Y(
            "display_name:N",
            sort=alt.SortField(field="probability", order="descending"),
            title=None,
            axis=alt.Axis(labelLimit=210, labelColor="#1F2933"),
        )
        bars = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=18)
            .encode(
                x=alt.X(
                    "probability:Q",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%", title="Xác suất dự đoán", gridColor="#EAE2D3"),
                ),
                y=y_enc,
                color=alt.Color(
                    "status:N",
                    scale=alt.Scale(
                        domain=["Đạt ngưỡng", "Gợi ý cao nhất", "Dưới ngưỡng"],
                        range=["#1E3A5F", "#B8860B", "#D8D0C3"],
                    ),
                    legend=alt.Legend(title=None, orient="bottom"),
                ),
                tooltip=[
                    alt.Tooltip("display_name:N", title="Thể loại"),
                    alt.Tooltip("probability:Q", title="Xác suất", format=".1%"),
                    alt.Tooltip("threshold:Q", title="Ngưỡng áp dụng", format=".1%"),
                    alt.Tooltip("status:N", title="Kết quả"),
                ],
            )
        )
        ticks = (
            alt.Chart(chart_df)
            .mark_tick(color="#B8860B", thickness=2.5, size=18)
            .encode(
                x="threshold:Q",
                y=y_enc,
                tooltip=[
                    alt.Tooltip("display_name:N", title="Thể loại"),
                    alt.Tooltip("threshold:Q", title="Vạch ngưỡng", format=".1%"),
                ],
            )
        )
        layered = (
            (bars + ticks)
            .properties(height=height, background="transparent")
            .configure_view(stroke=None)
        )
        st.altair_chart(layered, use_container_width=True)
    except ImportError:
        st.bar_chart(
            chart_df.set_index("display_name")["probability"],
            horizontal=True,
            height=height,
            color="#1E3A5F",
        )


def _render_horizontal_bar_chart(
    df: pd.DataFrame,
    label_col: str,
    value_col: str,
    x_title: str,
    height: int = 580,
    color: str = "#1E3A5F",
    sort_by_value: bool = True,
) -> None:
    if df.empty:
        return
    ordered_df = df.sort_values(value_col, ascending=False).reset_index(drop=True) if sort_by_value else df.copy()
    try:
        import altair as alt

        y_sort = alt.SortField(field=value_col, order="descending") if sort_by_value else ordered_df[label_col].tolist()
        chart = (
            alt.Chart(ordered_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=color)
            .encode(
                x=alt.X(f"{value_col}:Q", title=x_title, axis=alt.Axis(gridColor="#EAE2D3")),
                y=alt.Y(
                    f"{label_col}:N",
                    sort=y_sort,
                    title=None,
                    axis=alt.Axis(labelLimit=240, labelColor="#1F2933"),
                ),
                tooltip=[
                    alt.Tooltip(label_col, title="Hạng mục"),
                    alt.Tooltip(value_col, title=x_title),
                ],
            )
            .properties(height=height, background="transparent")
            .configure_view(stroke=None)
        )
        st.altair_chart(chart, use_container_width=True)
    except ImportError:
        st.bar_chart(ordered_df.set_index(label_col)[value_col], horizontal=True, height=height, color=color)


def _render_length_histogram(df_stories: pd.DataFrame) -> None:
    """Biểu đồ cột dọc phân bố độ dài tóm tắt truyện (chia 20 khoảng 0–1000+ từ)."""
    if df_stories.empty or "n_words" not in df_stories.columns:
        return
    words = pd.to_numeric(df_stories["n_words"], errors="coerce").dropna()
    if words.empty:
        return

    clipped = words.clip(lower=0, upper=1000)
    edges = np.linspace(0, 1000, 21)
    counts, _ = np.histogram(clipped, bins=edges)
    labels = [
        f"{int(edges[i])}–{int(edges[i + 1])}+" if i == 19 else f"{int(edges[i]) + (1 if i > 0 else 0)}–{int(edges[i + 1])}"
        for i in range(20)
    ]
    hist_df = pd.DataFrame(
        {
            "bin_order": list(range(20)),
            "Khoảng số từ": labels,
            "Số truyện": [int(c) for c in counts],
        }
    )

    try:
        import altair as alt

        chart = (
            alt.Chart(hist_df)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color="#B8860B")
            .encode(
                x=alt.X(
                    "Khoảng số từ:N",
                    sort=alt.SortField(field="bin_order", order="ascending"),
                    title="Độ dài tóm tắt (số từ)",
                    axis=alt.Axis(labelAngle=-35, labelColor="#1F2933"),
                ),
                y=alt.Y(
                    "Số truyện:Q",
                    title="Số truyện",
                    axis=alt.Axis(gridColor="#EAE2D3"),
                ),
                tooltip=[
                    alt.Tooltip("Khoảng số từ:N", title="Khoảng số từ"),
                    alt.Tooltip("Số truyện:Q", title="Số truyện"),
                ],
            )
            .properties(height=400, background="transparent")
            .configure_view(stroke=None)
        )
        st.altair_chart(chart, use_container_width=True)
    except ImportError:
        st.bar_chart(hist_df.set_index("Khoảng số từ")["Số truyện"], height=400, color="#B8860B")

    st.caption(
        f"Thống kê độ dài văn án: tối thiểu {int(words.min()):,} từ · trung vị {words.median():.0f} từ · "
        f"trung bình {words.mean():.1f} từ · tối đa {int(words.max()):,} từ "
        "(các truyện > 1.000 từ được gộp vào cột 951–1000+)."
    )


def _show_saved_figure(fname: str) -> bool:
    fig_path = FIGURES_DIR / fname
    if not fig_path.exists():
        st.info(f"Chưa tìm thấy biểu đồ `{fname}` trong `outputs/figures/`.")
        return False
    st.image(str(fig_path), use_container_width=True)
    return True


def _on_sample_change() -> None:
    choice = st.session_state.get("sample_choice", "Tự nhập văn bản mới")
    st.session_state["story_input_text"] = SAMPLE_SUMMARIES.get(choice, "")
    st.session_state.pop("fetched_story_meta", None)


def _render_genre_card(item: dict, keywords: list[tuple[str, float]], is_fallback: bool = False) -> None:
    prob_pct = max(0.0, min(100.0, float(item["probability"]) * 100.0))
    thresh_pct = float(item["threshold"]) * 100.0
    name_safe = html.escape(str(item["display_name"]))
    card_cls = "vl-genre-card is-fallback" if is_fallback else "vl-genre-card"

    if keywords:
        chips = "".join(
            f'<span class="vl-kw-chip" title="Trọng số: +{score:.3f}">{html.escape(kw)}</span>'
            for kw, score in keywords
        )
    else:
        chips = '<span class="vl-kw-label">Ngữ cảnh tổng hợp</span>'

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="vl-card-top">
                <span class="vl-card-title">{name_safe}</span>
                <span class="vl-card-prob">{prob_pct:.1f}% <span class="vl-card-thresh">/ ngưỡng {thresh_pct:.0f}%</span></span>
            </div>
            <div class="vl-prog-track">
                <div class="vl-prog-fill" style="width: {prob_pct:.1f}%;"></div>
            </div>
            <div class="vl-kw-row">
                <span class="vl-kw-label">Từ khóa chính:</span>
                {chips}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_tab() -> None:
    """Tab 1: Bố cục trên–dưới gọn gàng như ứng dụng thực tế kèm giải thích từ khóa."""
    if "story_input_text" not in st.session_state:
        st.session_state["story_input_text"] = ""

    with st.container(border=True):
        c_model, c_sample, c_thresh = st.columns([2.2, 2.0, 1.1])
        with c_model:
            selected_key = st.selectbox(
                "Mô hình phân loại",
                options=list(MODEL_UI_META.keys()),
                format_func=lambda k: MODEL_UI_META[k]["option"],
            )
        with c_sample:
            st.selectbox(
                "Văn bản gợi ý",
                options=list(SAMPLE_SUMMARIES.keys()),
                index=0,
                key="sample_choice",
                on_change=_on_sample_change,
            )
        with c_thresh:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            with st.popover("Ngưỡng lọc", use_container_width=True):
                use_tuned = st.checkbox("Dùng ngưỡng tối ưu theo từng thể loại", value=True)
                fixed_threshold = float(DEFAULT_THRESHOLD)
                if not use_tuned:
                    fixed_threshold = st.slider(
                        "Ngưỡng cố định",
                        min_value=0.10,
                        max_value=0.90,
                        value=float(DEFAULT_THRESHOLD),
                        step=0.05,
                    )

        c_url, c_fetch = st.columns([4.2, 1.1])
        with c_url:
            story_url = st.text_input(
                "Đường dẫn trang truyện",
                key="story_url_input",
                placeholder="Hoặc dán link truyện (wetruyen.com, truyenfull.live, metruyenchu.com.vn, webnovel.vn...)",
                label_visibility="collapsed",
            )
        with c_fetch:
            fetch_clicked = st.button("Lấy văn án", use_container_width=True)

        if fetch_clicked:
            if not story_url.strip():
                st.warning("Vui lòng nhập đường dẫn trang truyện.")
            else:
                try:
                    with st.spinner("Đang lấy nội dung từ liên kết..."):
                        fetched_story = fetch_story_from_url(story_url)
                    st.session_state["story_input_text"] = fetched_story["summary"]
                    st.session_state["fetched_story_meta"] = fetched_story
                    st.session_state.pop("last_prediction", None)
                    st.rerun()
                except (ValueError, RuntimeError) as exc:
                    st.warning(str(exc))

        fetched_meta = st.session_state.get("fetched_story_meta")
        if fetched_meta and st.session_state.get("story_input_text", "").strip() == fetched_meta.get("summary", "").strip():
            title_txt = html.escape(str(fetched_meta.get("title") or "Không rõ tên truyện"))
            src_txt = html.escape(str(fetched_meta.get("source") or ""))
            src_part = f" · <span style='color: var(--vl-muted);'>{src_txt}</span>" if src_txt else ""
            st.markdown(
                f'<div class="vl-source-note">Đã lấy văn án: <strong>{title_txt}</strong>{src_part}</div>',
                unsafe_allow_html=True,
            )

        user_text = st.text_area(
            "Nội dung giới thiệu / tóm tắt truyện",
            key="story_input_text",
            placeholder="Nhập hoặc dán đoạn giới thiệu / tóm tắt truyện tiếng Việt vào đây...",
            height=155,
        )

        word_count = len(user_text.split()) if user_text.strip() else 0
        c_info, c_btn = st.columns([3.2, 1.2])
        with c_info:
            st.caption(f"{word_count} từ")
        with c_btn:
            submitted = st.button("Phân loại thể loại", type="primary", use_container_width=True)

    if submitted:
        if not user_text.strip():
            st.warning("Vui lòng nhập hoặc chọn một đoạn giới thiệu truyện trước khi phân loại.")
            return

        t0 = time.perf_counter()
        cleaned, tokens = preprocess_text(user_text, stopwords=get_stopwords())
        probs = predict_story_probs(selected_key, tokens)
        thresholds = get_thresholds_for_model(selected_key, use_tuned=use_tuned, fixed_threshold=fixed_threshold)
        pred_flags = apply_thresholds(probs[None, :], thresholds=thresholds, ensure_non_empty=True)[0]

        results = sorted(
            [
                {
                    "index": idx,
                    "label": label,
                    "display_name": GENRE_DISPLAY_NAMES.get(label, label),
                    "probability": float(probs[idx]),
                    "threshold": float(thresholds[idx]),
                    "meets_threshold": bool(probs[idx] >= thresholds[idx]),
                    "predicted": bool(pred_flags[idx]),
                }
                for idx, label in enumerate(GENRE_LABELS)
            ],
            key=lambda item: item["probability"],
            reverse=True,
        )

        matched_results = [r for r in results if r["meets_threshold"]]
        target_for_explain = matched_results if matched_results else [next((r for r in results if r["predicted"]), results[0])]
        explain_indices = [int(r["index"]) for r in target_for_explain]
        keywords_map = explain_story_keywords(selected_key, tokens, explain_indices, top_k=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        active_meta = st.session_state.get("fetched_story_meta")
        web_genres: list[str] = []
        if active_meta and user_text.strip() == str(active_meta.get("summary", "")).strip():
            web_genres = list(active_meta.get("web_genres") or [])

        st.session_state["last_prediction"] = {
            "model_name": MODEL_UI_META[selected_key]["name"],
            "elapsed_ms": elapsed_ms,
            "cleaned": cleaned,
            "tokens": tokens,
            "results": results,
            "keywords_map": keywords_map,
            "web_genres": web_genres,
        }

    pred_state = st.session_state.get("last_prediction")
    if not pred_state:
        return

    results = pred_state["results"]
    matched_results = [r for r in results if r["meets_threshold"]]
    keywords_map = pred_state["keywords_map"]

    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1.1, 1.0], gap="large")

    with col_left:
        st.markdown('<div class="vl-section-head">Kết quả dự đoán & Từ khóa chính</div>', unsafe_allow_html=True)

        if matched_results:
            badges_html = "".join(
                f'<span class="vl-badge">{html.escape(r["display_name"])} · {r["probability"] * 100:.0f}%</span>'
                for r in matched_results
            )
            st.markdown(
                f'<div class="vl-badge-wrap">{badges_html}'
                f'<span class="vl-meta-pill">{html.escape(pred_state["model_name"])} · {pred_state["elapsed_ms"]:.0f} ms</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            for item in matched_results:
                _render_genre_card(item, keywords_map.get(int(item["index"]), []), is_fallback=False)
        else:
            fallback = next((r for r in results if r["predicted"]), results[0])
            st.markdown(
                f'<div class="vl-badge-wrap">'
                f'<span class="vl-badge vl-badge-fallback">Gợi ý: {html.escape(fallback["display_name"])} · {fallback["probability"] * 100:.0f}%</span>'
                f'<span class="vl-meta-pill">{html.escape(pred_state["model_name"])} · {pred_state["elapsed_ms"]:.0f} ms</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.caption("Không có thể loại nào vượt ngưỡng lọc — hiển thị thể loại có xác suất cao nhất.")
            _render_genre_card(fallback, keywords_map.get(int(fallback["index"]), []), is_fallback=True)

        web_genres = pred_state.get("web_genres") or []
        if web_genres:
            pred_label_set = {r["label"] for r in (matched_results or [next((r for r in results if r["predicted"]), results[0])])}
            overlap_count = sum(1 for g in web_genres if g in pred_label_set)
            with st.expander(f"Đối chiếu với thể loại gốc trên trang web (khớp {overlap_count}/{len(web_genres)})"):
                tags_html = "".join(
                    f'<span class="vl-web-tag {"is-matched" if g in pred_label_set else ""}">'
                    f'{html.escape(GENRE_DISPLAY_NAMES.get(g, g))}</span>'
                    for g in web_genres
                )
                st.markdown(f"<div>{tags_html}</div>", unsafe_allow_html=True)
                st.caption("Các thẻ màu vàng đồng là thể loại trùng khớp với kết quả dự đoán.")

    with col_right:
        head_col, toggle_col = st.columns([1.5, 1.0])
        with head_col:
            st.markdown('<div class="vl-section-head">Phân bố xác suất</div>', unsafe_allow_html=True)
        with toggle_col:
            view_mode = st.radio(
                "Phạm vi hiển thị",
                options=["Top 10", "Đủ 35"],
                index=0,
                horizontal=True,
                label_visibility="collapsed",
                key="prob_view_mode",
            )

        display_rows = results[:10] if view_mode == "Top 10" else results
        chart_df = pd.DataFrame(
            [
                {
                    "display_name": r["display_name"],
                    "probability": r["probability"],
                    "threshold": r["threshold"],
                    "status": (
                        "Đạt ngưỡng"
                        if r["meets_threshold"]
                        else ("Gợi ý cao nhất" if r["predicted"] else "Dưới ngưỡng")
                    ),
                }
                for r in display_rows
            ]
        )
        chart_height = 360 if view_mode == "Top 10" else 760
        _render_prob_threshold_chart(chart_df, height=chart_height)
        st.caption("Thanh đứng màu vàng đồng là mức ngưỡng áp dụng riêng của từng thể loại.")

    detail_df = pd.DataFrame(
        {
            "Thể loại": [r["display_name"] for r in results],
            "Xác suất (%)": [round(r["probability"] * 100, 1) for r in results],
            "Ngưỡng (%)": [round(r["threshold"] * 100, 1) for r in results],
            "Kết luận": [
                "Đạt ngưỡng" if r["meets_threshold"] else ("Dự phòng" if r["predicted"] else "Không")
                for r in results
            ],
        }
    )
    with st.expander(f"Chi tiết đầy đủ {len(GENRE_LABELS)} thể loại & văn bản sau tiền xử lý"):
        st.dataframe(
            detail_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Xác suất (%)": st.column_config.ProgressColumn(
                    "Xác suất (%)",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                ),
                "Ngưỡng (%)": st.column_config.NumberColumn("Ngưỡng (%)", format="%.1f%%"),
            },
        )
        st.markdown("**Văn bản đã chuẩn hóa:**")
        st.code(pred_state["cleaned"] or "(rỗng)", language=None)
        st.markdown("**Từ khóa đã tách:**")
        st.code(pred_state["tokens"] or "(rỗng)", language=None)


def _format_experiments_table(exp_df: pd.DataFrame) -> pd.DataFrame:
    if exp_df.empty:
        return exp_df
    rename_cols = {
        "model_name": "Mô hình",
        "feature_type": "Đặc trưng",
        "macro_f1": "Macro-F1",
        "micro_f1": "Micro-F1",
        "samples_f1": "Samples-F1",
        "macro_ap": "Macro PR-AUC",
        "accuracy": "Khớp trọn bộ",
        "hamming_loss": "Hamming Loss",
    }
    keep_cols = [c for c in rename_cols if c in exp_df.columns]
    out = exp_df[keep_cols].rename(columns=rename_cols).copy()
    for num_col in ["Macro-F1", "Micro-F1", "Samples-F1", "Macro PR-AUC", "Khớp trọn bộ", "Hamming Loss"]:
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce").round(4)
    return out


def render_insights_tab() -> None:
    """Tab 2: Khám phá dữ liệu & đánh giá mô hình gọn theo lựa chọn, không nhồi ảnh."""
    df_stories = load_dataset_csv(str(STORIES_CSV))
    exp_df = load_dataset_csv(str(EXPERIMENTS_CSV))

    n_stories = f"{len(df_stories):,}" if not df_stories.empty else "20,815"
    avg_labels = f"{df_stories['n_labels'].mean():.2f}" if (not df_stories.empty and "n_labels" in df_stories.columns) else "3.06"
    best_macro = "0.4132"
    best_name = "Linear SVM"
    if not exp_df.empty and "macro_f1" in exp_df.columns:
        best_row = exp_df.sort_values("macro_f1", ascending=False).iloc[0]
        best_macro = f"{float(best_row['macro_f1']):.4f}"
        best_name = str(best_row.get("model_name", "Linear SVM")).replace(" (TF-IDF)", "")

    k1, k2, k3 = st.columns(3)
    kpis = [
        ("Tổng số truyện", n_stories, ""),
        ("Số thể loại", str(len(GENRE_LABELS)), f"TB {avg_labels} nhãn / truyện"),
        ("Mô hình tốt nhất", best_name, f"Macro-F1 {best_macro}"),
    ]
    for col, (lbl, val, sub) in zip([k1, k2, k3], kpis):
        sub_html = f'<div class="vl-kpi-sub">{html.escape(sub)}</div>' if sub else ""
        with col:
            st.markdown(
                f"""
                <div class="vl-kpi-box">
                    <div class="vl-kpi-label">{html.escape(lbl)}</div>
                    <div class="vl-kpi-value">{html.escape(val)}</div>
                    {sub_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    section = st.radio(
        "Chế độ xem phân tích",
        options=["Hiệu năng mô hình", "Phân tích lỗi", "Dữ liệu & Thể loại"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
        key="insights_section_mode",
    )

    if section == "Hiệu năng mô hình":
        if not exp_df.empty:
            st.markdown('<div class="vl-section-head">Kết quả đánh giá mô hình</div>', unsafe_allow_html=True)
            formatted_exp = _format_experiments_table(exp_df)
            st.dataframe(
                formatted_exp,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Macro-F1": st.column_config.NumberColumn(format="%.4f"),
                    "Micro-F1": st.column_config.NumberColumn(format="%.4f"),
                    "Samples-F1": st.column_config.NumberColumn(format="%.4f"),
                    "Macro PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                    "Khớp trọn bộ": st.column_config.NumberColumn(format="%.4f"),
                    "Hamming Loss": st.column_config.NumberColumn(format="%.4f"),
                },
            )

        chart_options = {
            "So sánh tổng thể các mô hình": "all_models_comparison.png",
            "Đường học Deep Learning — MLP (TF-IDF)": "dl_learning_curves.png",
            f"Chi tiết {len(GENRE_LABELS)} thể loại — Linear SVM": "ml_f1_per_label.png",
        }
        chosen_chart = st.selectbox("Chọn biểu đồ cần xem", options=list(chart_options.keys()))
        _show_saved_figure(chart_options[chosen_chart])

    elif section == "Phân tích lỗi":
        err_options = [
            "Hiệu năng theo phân khúc văn bản (độ dài, cấu trúc, nguồn)",
            "Ma trận cặp thể loại hay nhầm lẫn (Linear SVM)",
        ]
        chosen_err = st.selectbox("Chọn góc phân tích cần xem", options=err_options)

        if chosen_err == err_options[0]:
            _show_saved_figure("error_analysis_slices.png")
            slice_df = load_dataset_csv(str(TABLES_DIR / "error_analysis_by_slice.csv"))
            if not slice_df.empty:
                with st.expander("Xem bảng số liệu chi tiết theo từng phân khúc"):
                    st.dataframe(slice_df, use_container_width=True, hide_index=True)
        else:
            _show_saved_figure("error_confusion_pairs.png")
            cases_df = load_dataset_csv(str(TABLES_DIR / "error_cases_sample.csv"))
            if not cases_df.empty:
                with st.expander("Xem 12 truyện mẫu thuộc 4 nhóm lỗi tiêu biểu"):
                    st.dataframe(cases_df, use_container_width=True, hide_index=True)

    else:
        eda_options = [
            f"Phân bố {len(GENRE_LABELS)} thể loại",
            "Phân bố độ dài tóm tắt (số từ)",
            "Nguồn thu thập & số nhãn mỗi truyện",
        ]
        chosen_eda = st.selectbox("Chọn biểu đồ dữ liệu cần xem", options=eda_options)

        if chosen_eda == eda_options[0]:
            label_cols = [f"label_{g}" for g in GENRE_LABELS if f"label_{g}" in df_stories.columns] if not df_stories.empty else []
            if label_cols:
                counts_s = df_stories[label_cols].sum().sort_values(ascending=False)
                genre_dist_df = pd.DataFrame(
                    {
                        "Thể loại": [GENRE_DISPLAY_NAMES.get(c.replace("label_", ""), c) for c in counts_s.index],
                        "Số truyện": [int(v) for v in counts_s.values],
                    }
                )
                _render_horizontal_bar_chart(
                    genre_dist_df,
                    label_col="Thể loại",
                    value_col="Số truyện",
                    x_title="Số truyện",
                    height=680,
                    color="#1E3A5F",
                )
        elif chosen_eda == eda_options[1]:
            _render_length_histogram(df_stories)
        else:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                if not df_stories.empty and "source" in df_stories.columns:
                    src_counts = df_stories["source"].value_counts()
                    src_df = pd.DataFrame(
                        {
                            "Nguồn": [str(k) for k in src_counts.index],
                            "Số truyện": [int(v) for v in src_counts.values],
                        }
                    )
                    st.markdown("**Phân bố theo 4 nguồn truyện**")
                    _render_horizontal_bar_chart(
                        src_df,
                        label_col="Nguồn",
                        value_col="Số truyện",
                        x_title="Số truyện",
                        height=280,
                        color="#B8860B",
                    )
            with c2:
                if not df_stories.empty and "n_labels" in df_stories.columns:
                    n_lbl_counts = df_stories["n_labels"].value_counts().sort_index()
                    n_lbl_df = pd.DataFrame(
                        {
                            "Số nhãn": [f"{int(k)} nhãn" for k in n_lbl_counts.index],
                            "Số truyện": [int(v) for v in n_lbl_counts.values],
                        }
                    )
                    st.markdown("**Số lượng nhãn trên mỗi truyện**")
                    _render_horizontal_bar_chart(
                        n_lbl_df,
                        label_col="Số nhãn",
                        value_col="Số truyện",
                        x_title="Số truyện",
                        height=280,
                        color="#1E3A5F",
                        sort_by_value=False,
                    )


def main() -> None:
    st.set_page_config(
        page_title="Văn Lục — Phân loại Thể loại Truyện Tiếng Việt",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_literary_theme_css()

    st.markdown(
        """
        <div class="vl-hero">
            <h1 class="vl-brand">Văn Lục · Nhận diện Thể loại Truyện</h1>
            <p class="vl-subtitle">
                Nhận diện thể loại tự động từ đoạn giới thiệu truyện.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_insights = st.tabs(["Phân loại truyện", "Phân tích & Đánh giá"])
    with tab_predict:
        render_prediction_tab()
    with tab_insights:
        render_insights_tab()


if __name__ == "__main__":
    main()
