import warnings

import joblib
import pandas as pd
import sklearn
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

from booking import CATEGORIES, FEATURES, MODEL_PATH, NUMERIC_FIELDS

st.set_page_config(page_title="Prediksi Pembatalan Booking Hotel", layout="wide")


@st.cache_resource
def load_model(mtime_ns):
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        artifact = joblib.load(MODEL_PATH)
    if artifact["scikit_learn"] != sklearn.__version__:
        raise ValueError(f"Model dilatih dengan scikit-learn {artifact['scikit_learn']}.")
    return artifact["name"], artifact["pipeline"], artifact["threshold"]


st.title("Prediksi Pembatalan Booking Hotel")
st.write("Masukkan informasi reservasi untuk melihat prediksi dan probabilitas pembatalan.")

try:
    model_name, model, threshold = load_model(MODEL_PATH.stat().st_mtime_ns)
except FileNotFoundError:
    st.error("Model belum tersedia. Ekstrak seluruh ZIP Part 3 agar folder model ikut tersalin.")
    st.stop()
except (InconsistentVersionWarning, ImportError, ValueError, OSError, EOFError, KeyError) as error:
    st.error("Model gagal dimuat. Instal dependensi dari requirements.txt di interpreter proyek.")
    st.caption(str(error))
    st.stop()

st.caption(f"Model {model_name} · scikit-learn {sklearn.__version__}")

with st.form("booking"):
    st.subheader("Informasi reservasi")
    hotel_col, segment_col, deposit_col = st.columns(3)
    values = {
        "hotel": hotel_col.selectbox("Tipe hotel", CATEGORIES["hotel"]),
        "market_segment": segment_col.selectbox("Segmen pemesanan", CATEGORIES["market_segment"]),
        "deposit_type": deposit_col.selectbox("Tipe deposit", CATEGORIES["deposit_type"]),
    }
    left, right = st.columns(2)
    for index, (field, (label, default)) in enumerate(NUMERIC_FIELDS.items()):
        column = left if index < 5 else right
        values[field] = column.number_input(label, min_value=0, value=default, key=field)
    submitted = st.form_submit_button("Prediksi pembatalan", type="primary")

if submitted:
    if values["adults"] + values["children"] + values["babies"] == 0:
        st.error("Masukkan setidaknya satu tamu.")
        st.stop()

    row = pd.DataFrame([values], columns=FEATURES)
    probabilities = dict(zip(model.classes_, model.predict_proba(row)[0]))

    st.subheader("Hasil prediksi")
    if probabilities[1] >= threshold:
        st.warning("Booking diprediksi batal.")
    else:
        st.success("Booking diprediksi tidak batal.")

    cancel_col, keep_col = st.columns(2)
    cancel_col.metric("Probabilitas batal", f"{probabilities[1]:.1%}")
    keep_col.metric("Probabilitas tidak batal", f"{probabilities[0]:.1%}")
    st.progress(float(probabilities[1]), text="Skor pembatalan")
    st.caption(f"Ambang pembatalan {threshold:.1%}. Estimasi model berdasarkan data historis.")
