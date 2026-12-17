from functools import lru_cache
from pathlib import Path
import re
import warnings

import joblib
import sklearn
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

APP_DIR = Path(__file__).parent
MODEL_FILENAME = "model_sentimen_ikd.joblib"   # nama file model di repo (satu folder dengan app.py)
USE_STEMMING = True                            # harus sama dengan notebook training (Sastrawi aktif)
MAX_CHARS = 1000                               # batas panjang input demo
TRAIN_MAX_WORDS = 50                           # notebook training hanya memakai ulasan <= 50 kata
MIN_VOCAB_COVERAGE = 0.5                       # di bawah ini -> tampilkan peringatan "banyak kata asing"

st.set_page_config(page_title="Analisis Sentimen IKD", page_icon="🪪", layout="centered")


# ---------------------------------------------------------------- memuat model
def find_model_path() -> Path:
    preferred = APP_DIR / MODEL_FILENAME
    if preferred.exists():
        return preferred
    found = sorted(APP_DIR.glob("*.joblib"))
    if len(found) == 1:                         # hanya ada satu .joblib -> pakai itu
        return found[0]
    raise FileNotFoundError(
        f"File model '{MODEL_FILENAME}' tidak ditemukan di {APP_DIR}. "
        f"File .joblib yang ada: {[p.name for p in found] or 'tidak ada'}."
    )


def pick_first(data: dict, candidates: list, default=None):
    for key in candidates:
        if key in data and data[key] is not None:
            return data[key]
    return default


def find_vectorizer(model, tfidf):
    """TF-IDF terpisah (bundle) atau TF-IDF di dalam Pipeline."""
    if tfidf is not None:
        return tfidf
    for _, step in getattr(model, "steps", []):
        if hasattr(step, "vocabulary_"):
            return step
    return None


@st.cache_resource
def load_stemmer():
    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=10000)
def stem_token(token: str) -> str:
    return load_stemmer().stem(token)


@st.cache_resource
def load_bundle(path_str: str):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw = joblib.load(path_str)
    version_warnings = [str(w.message) for w in caught if "version" in str(w.message).lower()]

    if isinstance(raw, dict):
        model = pick_first(raw, ["model", "best_model", "pipeline", "classifier", "clf"])
        if model is None:
            raise KeyError(f"Objek model tidak ditemukan. Key di .joblib: {list(raw.keys())}")
        tfidf = pick_first(raw, ["tfidf", "vectorizer", "tfidf_vectorizer"])
        slang = pick_first(raw, ["slang_dict", "slang", "kamus_slang"], {})
        stops = pick_first(raw, ["stop_words", "stopwords", "stopword_list"], set())
        classes = pick_first(raw, ["classes", "class_names", "labels", "label_names"])
        sk_ver = pick_first(raw, ["sklearn_version", "scikit_learn_version"])
        name = pick_first(raw, ["model_name", "best_model_name", "algorithm"], type(model).__name__)
        all_models = pick_first(raw, ["all_models", "models"], {})
        metrics = pick_first(raw, ["metrics", "test_metrics"], {})
    else:  # file hanya berisi model (mis. Pipeline lengkap)
        model, tfidf, slang, stops = raw, None, {}, set()
        classes, sk_ver, name, all_models, metrics = None, None, type(raw).__name__, {}, {}

    models = dict(all_models) if isinstance(all_models, dict) else {}
    models.setdefault(name, model)

    for m in models.values():
        if find_vectorizer(m, tfidf) is None:
            raise ValueError("Tidak ada TF-IDF: bundle tidak punya 'tfidf' dan model bukan Pipeline ber-TF-IDF.")

    return {
        "models": models,
        "default_name": name,
        "tfidf": tfidf,
        "slang_dict": {str(k).lower().strip(): str(v).lower().strip() for k, v in dict(slang).items()},
        "stop_words": {str(w).lower().strip() for w in stops},
        "classes": list(classes) if classes is not None else None,
        "sklearn_version": sk_ver,
        "version_warnings": version_warnings,
        "metrics": metrics if isinstance(metrics, dict) else {},
    }


# ---------------------------------------------- preprocessing (identik dgn notebook)
def basic_clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_text(text: str, slang_dict: dict, stop_words: set):
    cleaned = basic_clean(text)
    tokens = []
    for tok in cleaned.split():
        tokens.extend(slang_dict.get(tok, tok).split())   # 1 slang bisa jadi frasa ("fc" -> "force close")
    after_slang = " ".join(tokens)

    filtered = [t for t in tokens if t and t not in stop_words]
    final = [stem_token(t) for t in filtered] if USE_STEMMING else filtered
    return after_slang, " ".join(final).strip()


# ------------------------------------------------------------------- prediksi
def class_names(model, bundle_classes):
    """Nama kelas sesuai urutan model.classes_ (aman untuk label string maupun angka)."""
    mc = list(getattr(model, "classes_", []))
    if mc and all(isinstance(c, str) for c in mc):
        return mc
    if bundle_classes is not None and len(bundle_classes) == len(mc):
        return [str(c) for c in bundle_classes]          # label angka -> nama, berdasar posisi
    return [str(c) for c in mc]


def predict_with_scores(model, tfidf, processed, bundle_classes):
    X = [processed] if hasattr(model, "steps") else tfidf.transform([processed])
    names = class_names(model, bundle_classes)
    mc = list(getattr(model, "classes_", range(len(names))))
    label = names[mc.index(model.predict(X)[0])]

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        return label, "proba", list(zip(names, map(float, probs)))
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        if s.ndim == 1:                                   # biner: >0 -> classes_[1]
            return label, "margin", (names[1] if len(names) > 1 else "kelas_1", float(s[0]))
        return label, "margin_multi", list(zip(names, map(float, s[0])))
    return label, None, None


def vocab_coverage(vectorizer, processed: str):
    vocab = vectorizer.vocabulary_
    toks = processed.split()
    known = sum(t in vocab for t in toks)
    return known, len(toks), vectorizer.transform([processed]).nnz


def set_example(text: str):
    st.session_state["input_ulasan"] = text


# ------------------------------------------------------------------------ UI
try:
    bundle = load_bundle(str(find_model_path()))
except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.stop()

with st.sidebar:
    st.header("Info Model")
    names = list(bundle["models"].keys())
    if len(names) > 1:
        chosen = st.selectbox("Model", names, index=names.index(bundle["default_name"]), key="model_choice")
    else:
        chosen = names[0]
    st.write(f"**Model aktif:** `{chosen}`")
    st.write(f"**Kamus slang:** `{len(bundle['slang_dict'])}` kata | **Stopword:** `{len(bundle['stop_words'])}` kata")
    st.write(f"**Stemming:** `{'Aktif (Sastrawi)' if USE_STEMMING else 'Nonaktif'}`")
    st.write(f"**scikit-learn:** `{sklearn.__version__}`" +
             (f" (training: `{bundle['sklearn_version']}`)" if bundle["sklearn_version"] else ""))
    if (bundle["sklearn_version"] and str(bundle["sklearn_version"]) != sklearn.__version__) or bundle["version_warnings"]:
        st.warning("Versi scikit-learn saat training berbeda dengan server. Samakan di requirements.txt.")
    if chosen in bundle["metrics"]:
        st.write("**Evaluasi data uji:**")
        for k, v in dict(bundle["metrics"][chosen]).items():
            st.write(f"- {k}: `{v:.4f}`" if isinstance(v, (int, float)) else f"- {k}: `{v}`")

st.title("Klasifikasi Sentimen Ulasan IKD")
st.caption(f"Aplikasi Identitas Kependudukan Digital (IKD) — TF-IDF N-Gram + SMOTE + Hyperparameter Tuning | Model aktif: {chosen}")

st.write("Coba contoh ulasan cepat:")
c1, c2 = st.columns(2)
with c1:
    st.button("Contoh Positif", on_click=set_example,
              args=("Aplikasinya sangat membantu, sekarang tidak perlu bawa fotokopi KTP lagi.",))
with c2:
    st.button("Contoh Negatif", on_click=set_example,
              args=("Sudah berkali-kali gagal verifikasi wajah dan sering eror saat aktivasi!",))

ulasan = st.text_area("Masukkan ulasan aplikasi IKD (bahasa Indonesia):", key="input_ulasan", height=130,
                      max_chars=MAX_CHARS,
                      placeholder="Contoh: Aplikasinya lemot dan gabisa login setelah update...")

if st.button("Prediksi Sentimen", type="primary"):
    if not ulasan or not ulasan.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
        st.stop()

    after_slang, processed = preprocess_text(ulasan, bundle["slang_dict"], bundle["stop_words"])
    if not processed:
        st.warning("Teks menjadi kosong setelah preprocessing (hanya tanda baca/emoji/stopword). "
                   "Coba tulis kalimat ulasan yang lebih lengkap.")
        st.stop()

    model = bundle["models"][chosen]
    vectorizer = find_vectorizer(model, bundle["tfidf"])
    known, total, nnz = vocab_coverage(vectorizer, processed)
    if nnz == 0:
        st.warning("Tidak ada satu pun kata yang dikenali model (bukan bahasa Indonesia atau kata di luar "
                   "kosakata ulasan IKD), sehingga prediksi tidak dapat dipercaya. Coba kalimat lain.")
        st.stop()

    label, score_type, score_data = predict_with_scores(model, bundle["tfidf"], processed, bundle["classes"])

    st.subheader("Hasil Prediksi")
    low = label.lower()
    (st.success if "positif" in low else st.error if "negatif" in low else st.info)(f"Sentimen: **{label.upper()}**")

    if known / total < MIN_VOCAB_COVERAGE:
        st.caption(f"Perhatian: hanya {known} dari {total} kata yang dikenali model; hasil kurang dapat diandalkan.")
    if len(ulasan.split()) > TRAIN_MAX_WORDS:
        st.caption(f"Catatan: model dilatih pada ulasan ≤ {TRAIN_MAX_WORDS} kata; ulasan yang lebih panjang bisa kurang akurat.")

    if score_type == "proba":
        st.write("**Probabilitas Kelas:**")
        for cls, p in score_data:
            st.write(f"- {cls}: **{p * 100:.2f}%**")
            st.progress(min(max(p, 0.0), 1.0))
    elif score_type == "margin":
        higher, margin = score_data
        st.write(f"**Skor Margin SVM (`decision_function`):** `{margin:.4f}`  \n"
                 f"*(≥ 0 cenderung ke `{higher}`, < 0 ke kelas lainnya; bukan persentase probabilitas)*")
    elif score_type == "margin_multi":
        st.write("**Skor Margin per Kelas:**")
        for cls, v in score_data:
            st.write(f"- {cls}: `{v:.4f}`")

    with st.expander("Lihat Detail Preprocessing"):
        st.write("**Teks Asli:**", ulasan)
        st.write("**Setelah Cleaning & Slang:**", after_slang)
        st.write("**Input Akhir ke Model:**", processed)
