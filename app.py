import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="📧",
    layout="wide",
)

st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border-left: 4px solid #4e73df;
    }
    .phishing-tag {
        background: #ffe0e0;
        color: #c0392b;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
    }
    .safe-tag {
        background: #e0f5e9;
        color: #1e8449;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ── Load & preprocess data ─────────────────────────────────────────────────────
@st.cache_data
def load_and_prepare(path="Phishing_Email.csv"):
    df = pd.read_csv(path, sep=",")
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    df = df.dropna(subset=["Email Text"]).drop_duplicates()

    df["label"] = df["Email Type"].map({"Safe Email": 0, "Phishing Email": 1})
    df["email_length"]      = df["Email Text"].apply(len)
    df["num_links"]         = df["Email Text"].str.count("http")
    df["num_words"]         = df["Email Text"].apply(lambda x: len(x.split()))
    df["num_numbers"]       = df["Email Text"].str.count(r"\d")
    urgent_words = ["urgent", "verify", "suspend", "login", "account", "bank"]
    df["urgent_word_count"] = df["Email Text"].apply(
        lambda x: sum(w in x.lower() for w in urgent_words)
    )
    return df

@st.cache_resource
def train_model(df):
    X, y = df["Email Text"], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    X_tr  = tfidf.fit_transform(X_train)
    X_te  = tfidf.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)

    return model, tfidf, y_test, y_pred

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📧 Phishing Detector")
    st.markdown("---")
    csv_path = st.text_input("Chemin vers le CSV", value="Phishing_Email.csv")
    page = st.radio(
        "Navigation",
        ["🏠 Vue d'ensemble", "📊 Analyse des features", "🤖 Modèle ML", "🔍 Prédire un email"],
    )
    st.markdown("---")
    st.caption("Basé sur un dataset de 17 538 emails")

# ── Load ───────────────────────────────────────────────────────────────────────
try:
    df = load_and_prepare(csv_path)
except FileNotFoundError:
    st.error(f"❌ Fichier introuvable : `{csv_path}`. Place le fichier CSV dans le même dossier que ce script.")
    st.stop()

model, tfidf, y_test, y_pred = train_model(df)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Vue d'ensemble
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Vue d'ensemble":
    st.title("🏠 Vue d'ensemble du dataset")

    counts = df["Email Type"].value_counts()
    safe_n    = counts.get("Safe Email", 0)
    phish_n   = counts.get("Phishing Email", 0)
    total     = len(df)
    accuracy  = round(accuracy_score(y_test, y_pred) * 100, 2)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📩 Emails total", f"{total:,}")
    c2.metric("✅ Emails sûrs", f"{safe_n:,}", f"{safe_n/total*100:.1f}%")
    c3.metric("🚨 Phishing", f"{phish_n:,}", f"{phish_n/total*100:.1f}%")
    c4.metric("🤖 Précision modèle", f"{accuracy}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    # Donut
    with col1:
        st.subheader("Répartition des emails")
        fig = px.pie(
            values=[safe_n, phish_n],
            names=["Safe Email", "Phishing Email"],
            color_discrete_sequence=["#2ecc71", "#e74c3c"],
            hole=0.55,
        )
        fig.update_traces(textinfo="percent+label", pull=[0, 0.05])
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # Distribution longueur emails (cap à 5000 chars pour la lisibilité)
    with col2:
        st.subheader("Distribution de la longueur des emails")
        df_vis = df[df["email_length"] < 5000]
        fig = px.histogram(
            df_vis, x="email_length", color="Email Type",
            nbins=80,
            color_discrete_map={"Safe Email": "#2ecc71", "Phishing Email": "#e74c3c"},
            labels={"email_length": "Longueur (caractères)", "count": "Nombre"},
            opacity=0.75,
        )
        fig.update_layout(barmode="overlay", legend_title="Type", margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    # Aperçu du dataset
    st.subheader("Aperçu des données")
    sample = df[["Email Text", "Email Type", "email_length", "num_links", "num_words", "urgent_word_count"]].head(20)
    st.dataframe(sample, use_container_width=True, height=380)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Analyse des features
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analyse des features":
    st.title("📊 Analyse des features")

    features = {
        "email_length":      "Longueur de l'email (caractères)",
        "num_links":         "Nombre de liens (http)",
        "num_words":         "Nombre de mots",
        "num_numbers":       "Nombre de chiffres",
        "urgent_word_count": "Mots urgents (urgent, verify…)",
    }

    feat = st.selectbox("Choisir une feature", list(features.keys()),
                        format_func=lambda k: features[k])

    col1, col2 = st.columns(2)

    # Box plot par type
    with col1:
        st.subheader("Boxplot par type d'email")
        cap = df[feat].quantile(0.99)
        df_cap = df[df[feat] <= cap]
        fig = px.box(
            df_cap, x="Email Type", y=feat, color="Email Type",
            color_discrete_map={"Safe Email": "#2ecc71", "Phishing Email": "#e74c3c"},
            labels={feat: features[feat], "Email Type": ""},
        )
        fig.update_layout(showlegend=False, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    # Violin
    with col2:
        st.subheader("Violin plot")
        fig = px.violin(
            df_cap, x="Email Type", y=feat, color="Email Type", box=True,
            color_discrete_map={"Safe Email": "#2ecc71", "Phishing Email": "#e74c3c"},
            labels={feat: features[feat], "Email Type": ""},
        )
        fig.update_layout(showlegend=False, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    # Moyennes comparées
    st.subheader("Moyennes comparées — toutes les features")
    means = df.groupby("Email Type")[list(features.keys())].mean().T.reset_index()
    means.columns = ["Feature", "Phishing Email", "Safe Email"]
    means["Feature"] = means["Feature"].map(features)

    fig = go.Figure()
    fig.add_bar(name="Safe Email",    x=means["Feature"], y=means["Safe Email"],    marker_color="#2ecc71")
    fig.add_bar(name="Phishing Email",x=means["Feature"], y=means["Phishing Email"],marker_color="#e74c3c")
    fig.update_layout(barmode="group", xaxis_tickangle=-20, margin=dict(t=10), legend_title="")
    st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    st.subheader("Matrice de corrélation (features numériques)")
    num_cols = list(features.keys()) + ["label"]
    corr = df[num_cols].corr()
    fig = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1, aspect="auto",
    )
    fig.update_layout(margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Modèle ML
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Modèle ML":
    st.title("🤖 Modèle de détection — Régression Logistique + TF-IDF")

    accuracy = accuracy_score(y_test, y_pred)
    report   = classification_report(y_test, y_pred, output_dict=True)
    cm       = confusion_matrix(y_test, y_pred)

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy",  f"{accuracy*100:.2f}%")
    c2.metric("Precision (phishing)", f"{report['1']['precision']*100:.2f}%")
    c3.metric("Recall (phishing)",    f"{report['1']['recall']*100:.2f}%")
    c4.metric("F1-score (phishing)",  f"{report['1']['f1-score']*100:.2f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    # Confusion matrix
    with col1:
        st.subheader("Matrice de confusion")
        fig = px.imshow(
            cm,
            labels=dict(x="Prédit", y="Réel", color="Emails"),
            x=["Safe", "Phishing"], y=["Safe", "Phishing"],
            text_auto=True,
            color_continuous_scale=["#eaf3de", "#185FA5"],
        )
        fig.update_layout(margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)
        tp = cm[1][1]; fn = cm[1][0]; fp = cm[0][1]; tn = cm[0][0]
        st.caption(f"✅ Vrais négatifs (safe→safe) : **{tn}** | ✅ Vrais positifs (phishing→phishing) : **{tp}**")
        st.caption(f"❌ Faux positifs (safe→phishing) : **{fp}** | ❌ Faux négatifs (phishing→safe) : **{fn}**")

    # Top mots
    with col2:
        st.subheader("Mots les plus discriminants")
        feature_names = tfidf.get_feature_names_out()
        coefs = model.coef_[0]
        n = 15

        top_phish = [(feature_names[i], coefs[i]) for i in coefs.argsort()[-n:][::-1]]
        top_safe  = [(feature_names[i], coefs[i]) for i in coefs.argsort()[:n]]

        tab1, tab2 = st.tabs(["🚨 Mots phishing", "✅ Mots safe"])
        with tab1:
            words, scores = zip(*top_phish)
            fig = px.bar(
                x=list(scores), y=list(words), orientation="h",
                color=list(scores), color_continuous_scale=["#fca5a5","#b91c1c"],
                labels={"x": "Coefficient TF-IDF", "y": ""},
            )
            fig.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False, margin=dict(t=5))
            st.plotly_chart(fig, use_container_width=True)
        with tab2:
            words, scores = zip(*top_safe)
            fig = px.bar(
                x=[abs(s) for s in scores], y=list(words), orientation="h",
                color=[abs(s) for s in scores], color_continuous_scale=["#bbf7d0","#15803d"],
                labels={"x": "Coefficient TF-IDF (abs)", "y": ""},
            )
            fig.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False, margin=dict(t=5))
            st.plotly_chart(fig, use_container_width=True)

    # Classification report table
    st.subheader("Rapport de classification détaillé")
    rep_df = pd.DataFrame(report).T
    rep_df = rep_df.drop(index=["accuracy"], errors="ignore")
    rep_df = rep_df.rename(index={"0": "Safe Email", "1": "Phishing Email"})
    rep_df = rep_df[["precision", "recall", "f1-score", "support"]].round(4)
    st.dataframe(rep_df.style.background_gradient(cmap="Greens", subset=["precision","recall","f1-score"]),
                 use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Prédire un email
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Prédire un email":
    st.title("🔍 Prédire un email")
    st.markdown("Colle le texte d'un email ci-dessous pour savoir s'il est phishing ou safe.")

    exemples = {
        "Exemple phishing": "Urgent! Your account has been suspended. Click here to verify your bank login immediately and avoid permanent closure. Free gift waiting!",
        "Exemple safe": "Hi, following up on our meeting last Tuesday regarding the Q3 report. Please find attached the revised figures. Let me know if you have questions. Thanks, Louise",
        "Vide": "",
    }
    choix = st.selectbox("Charger un exemple", list(exemples.keys()))
    email_input = st.text_area("Texte de l'email", value=exemples[choix], height=200)

    if st.button("🔍 Analyser", type="primary") and email_input.strip():
        vec   = tfidf.transform([email_input])
        pred  = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]

        st.markdown("---")
        col1, col2 = st.columns([1, 2])

        with col1:
            if pred == 1:
                st.error("🚨 **PHISHING DÉTECTÉ**")
                confidence = proba[1]
            else:
                st.success("✅ **EMAIL SÛR**")
                confidence = proba[0]

            st.metric("Confiance", f"{confidence*100:.1f}%")

            # Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba[1]*100,
                title={"text": "Probabilité de phishing (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": "#e74c3c" if proba[1] > 0.5 else "#2ecc71"},
                    "steps": [
                        {"range": [0, 40],  "color": "#eafaf1"},
                        {"range": [40, 70], "color": "#fef9e7"},
                        {"range": [70, 100],"color": "#fdedec"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 3}, "value": 50},
                },
            ))
            fig.update_layout(height=260, margin=dict(t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Indicateurs de l'email analysé")
            urgent_words = ["urgent","verify","suspend","login","account","bank"]
            stats = {
                "Longueur (caractères)": len(email_input),
                "Nombre de mots":        len(email_input.split()),
                "Liens (http)":          email_input.lower().count("http"),
                "Chiffres":              sum(c.isdigit() for c in email_input),
                "Mots urgents":          sum(w in email_input.lower() for w in urgent_words),
            }
            stat_df = pd.DataFrame(stats.items(), columns=["Indicateur", "Valeur"])
            st.dataframe(stat_df, use_container_width=True, hide_index=True)

            # Mots phishing trouvés dans l'email
            feature_names = tfidf.get_feature_names_out()
            coefs = model.coef_[0]
            top_phish_words = set(feature_names[i] for i in coefs.argsort()[-30:])
            found = [w for w in email_input.lower().split() if w in top_phish_words]
            if found:
                st.warning(f"⚠️ Mots suspects détectés : **{', '.join(set(found))}**")
            else:
                st.info("Aucun mot suspect parmi les top-30 mots phishing du modèle.")
