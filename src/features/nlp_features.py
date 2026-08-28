"""Clinical NLP features: BioBERT embeddings plus concept extraction.

Two embedding backends behind one interface:

- ``biobert`` (default): [CLS] embeddings (768-d) from
  ``dmis-lab/biobert-base-cased-v1.2``, reduced to 50 PCA components.
- ``tfidf_svd`` (fallback): TF-IDF over word n-grams reduced by truncated SVD.
  Deterministic, dependency-light, and it carries real signal. It exists
  because the draft it replaced fell back to *random noise* labeled as
  embeddings when the model download failed, which would have silently fed
  garbage to every downstream model. If a fallback happens here it is loud,
  and the backend actually used is persisted with the artifact so nothing can
  misreport how it was built.

On top of the dense embedding, a concept extractor pulls structured mentions
out of the text with regular expressions tuned to oncology notes: stage,
differentiation grade, margins, performance status, treatment modalities, and
breast biomarkers. These are appended as interpretable features.

Embeddings are cached on disk keyed by a content hash, because running
BioBERT over 5,000 notes on CPU is minutes of work that should happen once.

References:
    - Lee et al. (2020). BioBERT: a pre-trained biomedical language
      representation model for biomedical text mining. Bioinformatics.
    - Devlin et al. (2019). BERT. NAACL.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config.settings import settings

# ---------------------------------------------------------------------------
# Concept extraction patterns (tuned to oncology note language)
# ---------------------------------------------------------------------------

_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "1": 1, "2": 2, "3": 3, "4": 4}

_STAGE_RE = re.compile(r"stage\s+(IV|III|II|I|[1-4])\b", re.IGNORECASE)
_TNM_M1_RE = re.compile(r"\bM1\b|metastatic", re.IGNORECASE)
_GRADE_WORDS = [
    (re.compile(r"\bwell differentiated\b", re.I), 1),
    (re.compile(r"\bmoderately differentiated\b|\bintermediate grade\b", re.I), 2),
    (re.compile(r"\bpoorly differentiated\b|\bhigh grade\b", re.I), 3),
    (re.compile(r"\bundifferentiated\b|\banaplastic\b", re.I), 4),
]
_MARGIN_POS_RE = re.compile(r"margins? (?:positive|involved)|positive margin|R1 resection|R2 resection", re.I)
_MARGIN_NEG_RE = re.compile(r"margins? (?:negative|clear|uninvolved)|R0 resection|clear of tumor", re.I)
_SURGERY_RE = re.compile(
    r"resection|ectomy\b|mastectomy|lobectomy|colectomy|prostatectomy|pancreatectomy|Whipple|lumpectomy",
    re.I,
)
_CHEMO_RE = re.compile(
    r"chemotherapy|FOLFOX|FOLFIRINOX|CAPOX|AC-T|docetaxel|paclitaxel|carboplatin|cisplatin|"
    r"gemcitabine|pemetrexed|cyclophosphamide|systemic therapy",
    re.I,
)
_RADIATION_RE = re.compile(r"radiotherapy|radiation|IMRT|external beam", re.I)
_ER_POS_RE = re.compile(r"ER[- ]positive", re.I)
_ER_NEG_RE = re.compile(r"ER[- ]negative", re.I)
_HER2_POS_RE = re.compile(r"HER2[- ](?:amplified|positive)", re.I)
_HER2_NEG_RE = re.compile(r"HER2[- ]non[- ]amplified|HER2[- ]negative", re.I)
_KPS_RE = re.compile(r"Karnofsky performance status\s+(\d{2,3})", re.I)
_ECOG_RE = re.compile(r"ECOG performance status\s+([0-4])", re.I)
_PALLIATIVE_RE = re.compile(r"palliative|goals of care|prognosis guarded", re.I)
_DECLINE_RE = re.compile(
    r"weight loss|declining|deteriorat|increasing fatigue|reduced oral intake|"
    r"more assistance|failure to thrive",
    re.I,
)
_ROBUST_RE = re.compile(
    r"excellent functional|no constitutional symptoms|exceptionally well|"
    r"fully active|vigorous baseline",
    re.I,
)

ENTITY_FEATURE_NAMES = [
    "nlp_stage_mention",        # 0 = absent, 1..4 = stage
    "nlp_metastatic_mention",
    "nlp_grade_mention",        # 0 = absent, 1..4 = grade words
    "nlp_margin_positive",
    "nlp_margin_negative",
    "nlp_surgery_mention",
    "nlp_chemo_mention",
    "nlp_radiation_mention",
    "nlp_er_positive",
    "nlp_er_negative",
    "nlp_her2_positive",
    "nlp_kps_norm",             # KPS/ECOG mapped to [0, 1], 0.5 when absent
    "nlp_palliative_tone",
    "nlp_decline_tone",         # soft functional-decline language
    "nlp_robust_tone",          # soft thriving language
]


def extract_entities(note: str) -> list[float]:
    """Extract structured oncology concepts from one note."""
    stage = 0.0
    m = _STAGE_RE.search(note)
    if m:
        stage = float(_ROMAN.get(m.group(1).lower(), 0))

    grade = 0.0
    for pattern, value in _GRADE_WORDS:
        if pattern.search(note):
            grade = float(value)
            break

    kps_norm = 0.5
    m = _KPS_RE.search(note)
    if m:
        kps_norm = float(np.clip(int(m.group(1)), 0, 100)) / 100.0
    else:
        m = _ECOG_RE.search(note)
        if m:
            kps_norm = {0: 0.95, 1: 0.80, 2: 0.65, 3: 0.45, 4: 0.30}[int(m.group(1))]

    return [
        stage,
        float(bool(_TNM_M1_RE.search(note))),
        grade,
        float(bool(_MARGIN_POS_RE.search(note))),
        float(bool(_MARGIN_NEG_RE.search(note))),
        float(bool(_SURGERY_RE.search(note))),
        float(bool(_CHEMO_RE.search(note))),
        float(bool(_RADIATION_RE.search(note))),
        float(bool(_ER_POS_RE.search(note))),
        float(bool(_ER_NEG_RE.search(note))),
        float(bool(_HER2_POS_RE.search(note))),
        kps_norm,
        float(bool(_PALLIATIVE_RE.search(note))),
        float(bool(_DECLINE_RE.search(note))),
        float(bool(_ROBUST_RE.search(note))),
    ]


# ---------------------------------------------------------------------------
# Embedding backends
# ---------------------------------------------------------------------------


class _BioBERTEmbedder:
    """[CLS] embeddings from BioBERT. Lazy-loads model on first use."""

    name = "biobert"

    def __init__(self, model_name: str, max_length: int, batch_size: int) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        logger.info(f"Loading BioBERT: {self.model_name}")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.eval()
        # NOTE: never torch.set_grad_enabled(False) here; that flag is
        # process-global and would silently kill DeepSurv's backward pass
        # later in the pipeline. The embed loop uses a local no_grad instead.

    def embed(self, texts: list[str]) -> np.ndarray:
        import torch

        self._load()
        out: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            enc = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                hidden = self._model(**enc).last_hidden_state
            out.append(hidden[:, 0, :].numpy())
            if i and i % (self.batch_size * 20) == 0:
                logger.info(f"  embedded {i}/{len(texts)} notes")
        return np.vstack(out).astype(np.float32)


class _TfidfSvdEmbedder:
    """Deterministic TF-IDF + truncated SVD embedding (fallback backend)."""

    name = "tfidf_svd"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None

    def fit(self, texts: list[str]) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True
        )
        tf = self.vectorizer.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(self.dim, tf.shape[1] - 1),
                                random_state=settings.random_seed)
        self.svd.fit(tf)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.vectorizer is None:
            raise RuntimeError("tfidf_svd backend used before fit")
        return self.svd.transform(self.vectorizer.transform(texts)).astype(np.float32)


# ---------------------------------------------------------------------------
# Public feature extractor
# ---------------------------------------------------------------------------


class ClinicalNLPFeatures:
    """Dense note embeddings (PCA-reduced) plus concept features.

    Args:
        backend: "biobert", "tfidf_svd", or "auto" (try BioBERT, fall back
            loudly). The backend that actually ran is stored in
            ``backend_used_`` and persisted with the artifact.
        n_components: PCA components kept from the dense embedding.
        cache_dir: Where note embeddings are cached across runs.
    """

    def __init__(
        self,
        backend: str = "auto",
        model_name: str = settings.biobert_model,
        n_components: int = settings.nlp_pca_components,
        max_length: int = settings.nlp_max_seq_length,
        cache_dir: str | Path = "models/cache",
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.n_components = n_components
        self.max_length = max_length
        self.cache_dir = Path(cache_dir)
        self.pca: PCA | None = None
        self.backend_used_: str | None = None
        self._biobert: _BioBERTEmbedder | None = None
        self._tfidf: _TfidfSvdEmbedder | None = None

    # ------------------------------------------------------------------

    def _cache_key(self, texts: list[str]) -> Path:
        h = hashlib.sha256()
        h.update(self.backend_used_.encode())
        h.update(str(self.max_length).encode())
        for t in texts:
            h.update(t.encode())
        return self.cache_dir / f"emb_{h.hexdigest()[:20]}.npz"

    def _embed(self, texts: list[str]) -> np.ndarray:
        use_cache = len(texts) >= 50  # don't litter the cache with API one-offs
        cache = self._cache_key(texts) if use_cache else None
        if cache is not None and cache.exists():
            logger.info(f"Loading cached embeddings: {cache.name}")
            return np.load(cache)["emb"]
        if self.backend_used_ == "biobert":
            if self._biobert is None:
                self._biobert = _BioBERTEmbedder(
                    self.model_name, self.max_length, settings.nlp_batch_size
                )
            emb = self._biobert.embed(texts)
        else:
            emb = self._tfidf.embed(texts)
        if cache is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, emb=emb)
        return emb

    def _resolve_backend(self, texts: list[str]) -> None:
        """Decide and initialize the embedding backend (fit time only)."""
        if self.backend in ("biobert", "auto"):
            try:
                self._biobert = _BioBERTEmbedder(
                    self.model_name, self.max_length, settings.nlp_batch_size
                )
                self._biobert._load()
                self.backend_used_ = "biobert"
                return
            except Exception as exc:
                if self.backend == "biobert":
                    raise
                logger.warning(
                    f"BioBERT unavailable ({exc}); FALLING BACK to deterministic "
                    "tfidf_svd embeddings. Metrics will record this backend."
                )
        self._tfidf = _TfidfSvdEmbedder()
        self._tfidf.fit(texts)
        self.backend_used_ = "tfidf_svd"

    # ------------------------------------------------------------------

    def fit(self, notes: list[str] | pd.Series) -> ClinicalNLPFeatures:
        """Fit the backend (if needed) and the PCA reduction on train notes."""
        texts = notes.tolist() if isinstance(notes, pd.Series) else list(notes)
        logger.info(f"Fitting NLP features on {len(texts)} notes (backend={self.backend})")
        self._resolve_backend(texts)

        emb = self._embed(texts)
        n_comp = min(self.n_components, emb.shape[0], emb.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=settings.random_seed)
        self.pca.fit(emb)
        explained = float(self.pca.explained_variance_ratio_.sum())
        logger.info(
            f"NLP backend={self.backend_used_}: PCA {n_comp} components explain "
            f"{explained:.1%} of embedding variance"
        )
        return self

    def transform(self, notes: list[str] | pd.Series) -> np.ndarray:
        """PCA-reduced embedding plus concept features, shape (n, 50 + 13)."""
        if self.pca is None:
            raise RuntimeError("ClinicalNLPFeatures must be fitted before transform")
        texts = notes.tolist() if isinstance(notes, pd.Series) else list(notes)
        emb = self._embed(texts)
        dense = self.pca.transform(emb)
        entities = np.array([extract_entities(t) for t in texts], dtype=np.float64)
        return np.hstack([dense, entities]).astype(np.float64)

    def get_feature_names(self) -> list[str]:
        n = self.pca.n_components_ if self.pca is not None else self.n_components
        return [f"note_pc_{i + 1}" for i in range(n)] + list(ENTITY_FEATURE_NAMES)

    @property
    def explained_variance(self) -> float:
        return float(self.pca.explained_variance_ratio_.sum()) if self.pca is not None else 0.0

    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist PCA, backend identity, and (for tfidf_svd) the projection."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pca": self.pca,
                "backend_used": self.backend_used_,
                "model_name": self.model_name,
                "n_components": self.n_components,
                "max_length": self.max_length,
                "tfidf": self._tfidf,
            },
            path,
        )
        logger.info(f"Saved NLP features (backend={self.backend_used_}) to {path}")

    @classmethod
    def load(cls, path: str | Path) -> ClinicalNLPFeatures:
        state = joblib.load(path)
        obj = cls(
            backend=state["backend_used"],
            model_name=state["model_name"],
            n_components=state["n_components"],
            max_length=state["max_length"],
        )
        obj.pca = state["pca"]
        obj.backend_used_ = state["backend_used"]
        obj._tfidf = state.get("tfidf")
        if obj.backend_used_ == "biobert":
            obj._biobert = _BioBERTEmbedder(
                obj.model_name, obj.max_length, settings.nlp_batch_size
            )
        logger.info(f"Loaded NLP features (backend={obj.backend_used_}) from {path}")
        return obj
