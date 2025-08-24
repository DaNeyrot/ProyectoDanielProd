
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Clasificación de Eficiencia", page_icon="📊", layout="wide")

# ---------- Loader robusto (encoding/sep) ----------
def _try_read(path: str, encoding: str, sep: str):
    return pd.read_csv(path, encoding=encoding, sep=sep)

@st.cache_data
def load_data():
    candidates = [
        ("data/procesos_productivos_dataset.csv",),
        ("procesos_productivos_dataset.csv",),
    ]
    encodings = ["utf-8", "utf-8-sig", "latin-1"]
    seps = [",", ";", "\t"]
    last_err = None

    for (p,) in candidates:
        for enc in encodings:
            for s in seps:
                try:
                    df = _try_read(p, enc, s)
                    # Normalizar encabezados
                    df.columns = [str(c).replace("\ufeff","").strip() for c in df.columns]
                    # Separador incorrecto detectado (una sola columna gigante)
                    if df.shape[1] == 1 and ("," in df.columns[0] or ";" in df.columns[0]):
                        continue
                    # Quitar duplicados de columnas
                    df = df.loc[:, ~df.columns.duplicated(keep="first")]
                    # Quitar duplicados de filas y resetear índice
                    df = df.drop_duplicates().reset_index(drop=True)
                    return df
                except Exception as e:
                    last_err = e
                    continue
    raise FileNotFoundError(f"No se pudo leer el CSV. Último error: {last_err}")

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Relleno de nulos
    for col in df.columns:
        if df[col].dtype == "object":
            modo = df[col].mode()
            df[col] = df[col].fillna(modo.iloc[0] if not modo.empty else "desconocido")
        else:
            df[col] = df[col].fillna(df[col].mean())

    # Codificar solo features (no target)
    for col in df.select_dtypes(include=["object"]).columns:
        if col.lower().startswith("eficiencia"):
            continue
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    return df

def select_target_series(df: pd.DataFrame, base_name: str = "eficiencia") -> pd.Series:
    # Acepta variantes como 'eficiencia', 'Eficiencia', 'eficiencia.1', etc.
    cols = [c for c in df.columns if c.lower().startswith(base_name.lower())]
    if not cols:
        raise ValueError(f"No se encontró la columna '{base_name}'. Agrega esa columna al CSV.")
    s = df[cols[0]]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s.squeeze()

def train_classifier(df_clean: pd.DataFrame, y_series: pd.Series):
    # Evitar que columnas objetivo entren a X
    feature_cols = [c for c in df_clean.columns if not c.lower().startswith("eficiencia")]
    X = df_clean[feature_cols]
    y_raw = y_series.astype(str)

    y_le = LabelEncoder().fit(y_raw)
    y = y_le.transform(y_raw)
    strat = y if len(np.unique(y)) > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    return model, acc, cm, report, y_le.classes_.tolist(), feature_cols

def plot_confusion_matrix(cm, labels):
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_ylabel("Real"); ax.set_xlabel("Predicho")
    st.pyplot(fig)

def plot_feature_importance(model, features):
    if not hasattr(model, "feature_importances_"):
        st.info("El modelo no expone importancias de variables.")
        return
    imps = model.feature_importances_
    order = np.argsort(imps)[::-1]
    fig, ax = plt.subplots()
    sns.barplot(x=imps[order], y=np.array(features)[order], ax=ax)
    ax.set_title("Importancia de variables")
    st.pyplot(fig)

def main():
    st.title("📊 Clasificación de Eficiencia (Random Forest)")
    st.caption("Sin variable 'capacidad' — solo clasificación.")

    with st.sidebar:
        st.header("⚙️ Opciones")
        user_csv = st.file_uploader("Sube tu CSV (opcional)", type=["csv"])

    # Carga de datos
    if user_csv is not None:
        try:
            df = pd.read_csv(user_csv)
            df.columns = [str(c).replace("\ufeff","").strip() for c in df.columns]
            df = df.loc[:, ~df.columns.duplicated(keep="first")]
            df = df.drop_duplicates().reset_index(drop=True)
        except Exception as e:
            st.error(f"No se pudo leer el CSV subido: {e}")
            st.stop()
    else:
        df = load_data()

    st.subheader("1) Vista previa del dataset")
    st.dataframe(df.head())
    st.write("**Columnas detectadas:**", list(df.columns))

    # Target 'eficiencia'
    try:
        y_series = select_target_series(df, "eficiencia")
    except Exception as e:
        st.error(str(e))
        st.stop()

    # Preprocesamiento de features
    df_clean = preprocess_data(df)
    st.success("Datos procesados correctamente ✅")

    # Entrenamiento
    st.subheader("2) Entrenamiento del clasificador")
    try:
        model, acc, cm, report, classes, feat_cols = train_classifier(df_clean, y_series)
        st.write(f"**Accuracy:** {acc:.3f}")
        st.json(report)
        plot_confusion_matrix(cm, classes)
        plot_feature_importance(model, feat_cols)
    except Exception as e:
        st.error(f"Error en el clasificador: {e}")

    st.subheader("3) Reflexión final")
    st.info("La clasificación de *eficiencia* permite priorizar procesos y orientar la mejora continua.")

if __name__ == "__main__":
    main()
