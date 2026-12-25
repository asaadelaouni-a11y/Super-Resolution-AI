from __future__ import annotations

import logging
from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from image_metrics import calculate_metrics
from super_resolution import create_upsampler, enhance_image


logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner="Chargement du modèle Real-ESRGAN…")
def get_upsampler(scale: int, tile: int):
    return create_upsampler(scale=scale, tile=tile)


st.set_page_config(
    page_title="Clair | Amélioration d’image",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --ink: #172b3a;
        --muted: #627587;
        --gold: #187c77;
        --gold-deep: #116762;
        --line: #dce5e9;
        --paper: #f3f6f8;
    }
    html, body, [class*="css"] {
        font-family: "Segoe UI", Inter, "Helvetica Neue", sans-serif;
        color: var(--ink);
    }
    .stApp {
        background:
            radial-gradient(ellipse at 83% 0%, rgba(24, 124, 119, .06), transparent 34rem),
            var(--paper);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1320px;
        padding: 1.5rem 2rem 3rem;
    }
    h1, h2, h3 {
        font-family: "Segoe UI", Inter, "Helvetica Neue", sans-serif !important;
        letter-spacing: -0.025em;
        color: var(--ink);
    }
    .hero {
        position: relative;
        overflow: hidden;
        isolation: isolate;
        padding: 1.65rem 1.9rem 1.8rem;
        margin: 0 0 1.4rem;
        border: 1px solid #d5e3e5;
        border-radius: 16px;
        color: var(--ink);
        background:
            radial-gradient(ellipse at 92% 10%, rgba(24, 124, 119, .09), transparent 35%),
            linear-gradient(115deg, #ffffff 0%, #fbfdfd 65%, #f1f8f7 100%);
        box-shadow: 0 8px 24px rgba(23, 43, 58, .07);
    }
    .hero:before {
        content: "";
        position: absolute;
        z-index: 0;
        top: 0;
        left: 0;
        width: 5px;
        height: 100%;
        border-radius: 16px 0 0 16px;
        background: linear-gradient(180deg, #187c77, #79bdb6);
    }
    .hero-topline {
        position: relative;
        z-index: 1;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding-bottom: .95rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid #e8eff0;
    }
    .hero-nav {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: .3rem;
        margin-left: auto;
        margin-right: auto;
    }
    .hero-nav a {
        padding: .55rem .8rem;
        border-radius: 7px;
        color: #111827;
        font-size: .85rem;
        font-weight: 600;
        text-decoration: none;
        transition: color .15s ease, background .15s ease;
    }
    .hero-nav a:hover {
        color: #000000;
        background: #eff8f7;
    }
    .brand-lockup {
        display: flex;
        align-items: center;
        gap: .65rem;
        color: #183447;
        font-family: "Segoe UI", Inter, sans-serif;
        font-size: .98rem;
        font-weight: 750;
        letter-spacing: .12em;
    }
    .brand-mark {
        display: grid;
        width: 32px;
        height: 32px;
        place-items: center;
        border-radius: 9px;
        color: #ffffff;
        background: #187c77;
        font-size: .95rem;
        font-weight: 700;
        letter-spacing: 0;
    }
    .hero-edition {
        color: #172b3a;
        font-size: .72rem;
        font-weight: 600;
        letter-spacing: .04em;
        text-align: right;
    }
    .hero .brand-lockup {
        color: #172b3a;
    }
    .hero .hero-edition {
        color: #172b3a;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 180px;
        height: 180px;
        right: -90px;
        top: -100px;
        border: 1px solid rgba(24, 124, 119, .12);
        border-radius: 50%;
        box-shadow: 0 0 0 26px rgba(24,124,119,.035), 0 0 0 54px rgba(24,124,119,.02);
    }
    .hero-kicker {
        position: relative;
        z-index: 1;
        display: flex;
        align-items: center;
        gap: .65rem;
        margin-bottom: .45rem;
        color: #172b3a;
        font-size: .68rem;
        font-weight: 700;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .hero-kicker:before {
        content: "";
        width: 20px;
        height: 2px;
        background: #187c77;
    }
    .hero h1 {
        position: relative;
        z-index: 1;
        margin: 0 0 .35rem;
        color: #172b3a !important;
        font-size: clamp(1.7rem, 2.5vw, 2.25rem);
        font-weight: 700;
        line-height: 1.2;
        letter-spacing: -.035em;
        padding: 0 !important;
    }
    .hero h1 em {
        color: #172b3a;
        font-style: normal;
        font-weight: 700;
    }
    .hero-copy {
        position: relative;
        z-index: 1;
        max-width: 760px;
        margin: 0;
        color: #172b3a;
        font-size: .94rem;
        line-height: 1.55;
    }
    .section-title-row {
        display: flex;
        align-items: center;
        gap: .7rem;
        margin: .1rem 0 .35rem;
    }
    .section-number {
        display: grid;
        width: 30px;
        height: 30px;
        flex: 0 0 30px;
        place-items: center;
        border: 1px solid #b8d5d3;
        border-radius: 9px;
        color: #176f6b;
        background: #eff8f7;
        font-size: .78rem;
        font-weight: 700;
    }
    .section-heading {
        margin: .25rem 0 .2rem;
        font-family: "Segoe UI", Inter, sans-serif;
        font-size: 1.12rem;
        font-weight: 700;
        letter-spacing: -.025em;
        color: var(--ink);
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line) !important;
        border-radius: 12px !important;
        background: #ffffff;
        box-shadow: 0 4px 18px rgba(23, 43, 58, .035);
    }
    .section-copy {
        margin: 0 0 1rem;
        color: var(--muted);
        font-size: .92rem;
    }
    .panel-heading {
        margin: 0 0 .85rem;
        color: #187c77;
        font-size: .68rem;
        font-weight: 700;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .layout-nav a {
        display: block;
        padding: .65rem .55rem;
        border-bottom: 1px solid #edf1f3;
        color: #526879;
        font-size: .88rem;
        text-decoration: none;
        transition: color .15s ease, padding-left .15s ease;
    }
    .layout-nav a:hover {
        padding-left: .8rem;
        color: #116762;
    }
    .layout-nav a:before {
        content: "—";
        margin-right: .55rem;
        color: #187c77;
    }
    .aside-note {
        padding: .8rem;
        border: 1px solid #d6e8e7;
        border-radius: 10px;
        color: #385e61;
        background: #eff8f7;
        font-size: .8rem;
        line-height: 1.5;
    }
    .settings-note {
        height: 100%;
        padding: .85rem 1rem;
        border-left: 2px solid #187c77;
        color: #385e61;
        background: #eff8f7;
        font-size: .88rem;
        line-height: 1.55;
    }
    [data-testid="stFileUploader"] {
        padding: .8rem;
        border: 1px solid #e2e9ec;
        border-radius: 10px;
        background: #fbfcfd;
    }
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] [data-testid="stWidgetLabel"],
    [data-testid="stFileUploader"] [data-testid="stMarkdownContainer"],
    [data-testid="stFileUploader"] small {
        color: #263d4c !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        min-height: 125px;
        border: 1px dashed #b9c9d0;
        border-radius: 8px;
        background: #ffffff;
    }
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploaderDropzone"] p,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span {
        color: #617586 !important;
    }
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] button p,
    [data-testid="stFileUploaderDropzone"] button span {
        border: 1px solid #187c77 !important;
        border-radius: 7px !important;
        color: #ffffff !important;
        background: #187c77 !important;
        font-weight: 700 !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--gold-deep);
        background: #f4faf9;
    }
    [data-testid="stFileUploaderDropzone"] button {
        border-radius: 7px;
    }
    .stButton > button[kind="primary"],
    .stDownloadButton > button {
        min-height: 3rem;
        border: 1px solid #116762;
        border-radius: 8px;
        color: #ffffff;
        font-weight: 700;
        letter-spacing: .025em;
        background: #187c77;
        box-shadow: 0 5px 14px rgba(24, 124, 119, .16);
        transition: transform .18s ease, box-shadow .18s ease, background .18s ease;
    }
    .stButton > button[kind="primary"]:hover,
    .stDownloadButton > button:hover {
        transform: translateY(-1px);
        color: #ffffff;
        background: #116762;
        box-shadow: 0 8px 18px rgba(24, 124, 119, .22);
    }
    [data-testid="stMetric"] {
        padding: 1rem 1.1rem;
        border: 1px solid var(--line);
        border-radius: 10px;
        background: #ffffff;
        box-shadow: 0 4px 16px rgba(23, 43, 58, .035);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stImage"] img {
        border-radius: 8px;
        border: 1px solid var(--line);
    }
    div[data-testid="stAlert"] {
        border-radius: 9px;
        border-left-color: var(--gold) !important;
        background: #eff8f7 !important;
        color: #385e61 !important;
    }
    div[data-testid="stAlert"] > div {
        background: #eff8f7 !important;
    }
    div[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
    div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
        color: #385e61 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        border-color: #cbd7dc !important;
        border-radius: 8px !important;
        background: #ffffff !important;
        color: #243b4a !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] *,
    [data-testid="stSelectbox"] input {
        color: #243b4a !important;
        background-color: #ffffff !important;
    }
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #627587 !important;
    }
    .footnote {
        position: relative;
        overflow: hidden;
        margin-top: 2rem;
        padding: 1.3rem 1.5rem 1rem;
        border: 1px solid var(--line);
        border-radius: 12px;
        color: #526879;
        background: #ffffff;
        box-shadow: 0 4px 18px rgba(23, 43, 58, .035);
    }
    .footer-main {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 2rem;
        padding-bottom: 1rem;
    }
    .footer-brand {
        display: flex;
        align-items: center;
        gap: .6rem;
        margin-bottom: .55rem;
        color: #183447;
        font-family: "Segoe UI", Inter, sans-serif;
        font-size: .98rem;
        font-weight: 750;
        letter-spacing: .1em;
    }
    .footer-mark {
        display: grid;
        width: 27px;
        height: 27px;
        place-items: center;
        border-radius: 8px;
        color: #ffffff;
        background: #187c77;
        font-style: normal;
    }
    .footer-description {
        max-width: 430px;
        margin: 0;
        color: #627587;
        font-size: .87rem;
        line-height: 1.65;
    }
    .footer-meta {
        padding-top: .25rem;
        color: #187c77;
        font-size: .7rem;
        font-weight: 600;
        letter-spacing: .15em;
        text-align: right;
        text-transform: uppercase;
    }
    .footer-bottom {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        padding-top: .95rem;
        border-top: 1px solid #e7edf0;
        color: #718291;
        font-size: .75rem;
        letter-spacing: .025em;
    }
    .footer-bottom strong {
        color: #187c77;
        font-weight: 600;
    }
    @media (max-width: 700px) {
        [data-testid="stMainBlockContainer"] { padding: 1rem 1rem 2rem; }
        .hero { padding: 1.25rem; }
        .hero-topline { flex-wrap: wrap; margin-bottom: 1rem; }
        .hero-nav { order: 3; width: 100%; justify-content: flex-start; margin: 0; }
        .hero-nav a { padding: .5rem .65rem; font-size: .78rem; }
        .hero-edition { font-size: .58rem; }
        .section-heading { font-size: 1.12rem; }
        .footer-main, .footer-bottom { flex-direction: column; }
        .footer-meta { text-align: left; }
        .footnote { padding: 1.4rem 1.25rem 1rem; }
    }
    </style>
    <header class="hero">
      <div class="hero-topline">
        <div class="brand-lockup"><span class="brand-mark">C</span><span>CLAIR</span></div>
        <nav class="hero-nav" aria-label="Navigation principale">
          <a href="#import-image">Importer</a>
          <a href="#reglages-image">Réglages</a>
          <a href="#resultat-image">Résultat</a>
        </nav>
        <div class="hero-edition">Image studio<br>Édition · 01</div>
      </div>
      <div class="hero-kicker">Atelier d’image · IA générative</div>
      <h1>Révélez le meilleur<br><em>de vos images.</em></h1>
      <p class="hero-copy">Agrandissez et améliorez vos photos avec Real-ESRGAN.
      Importez une image, choisissez votre niveau de détail et récupérez un
      résultat haute résolution en quelques étapes.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

content_column, aside_column = st.columns([2.6, 1.15], gap="medium")

with aside_column:
    with st.container(border=True):
        st.markdown('<div id="reglages-image"></div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-heading">Réglages</div>', unsafe_allow_html=True)
        scale_label = st.selectbox("Agrandissement", ["×2", "×4"])
        scale = int(scale_label[1:])
        tile = st.selectbox(
            "Taille des tuiles",
            [256, 512, 0],
            format_func=lambda value: "Image entière" if value == 0 else str(value),
            help=(
                "Les tuiles réduisent l’utilisation de mémoire vidéo. "
                "Choisissez « Image entière » pour désactiver le traitement par tuiles."
            ),
        )
    with st.container(border=True):
        st.markdown('<div class="panel-heading">Référence · facultatif</div>', unsafe_allow_html=True)
        st.caption("Pour mesurer PSNR et SSIM, ajoutez la version haute résolution de la même image.")
        reference_file = st.file_uploader(
            "Image de référence",
            type=["png", "jpg", "jpeg", "webp", "bmp"],
            key="reference_image",
            label_visibility="collapsed",
        )
    st.markdown(
        '<div class="aside-note"><strong>Conseil</strong><br>'
        'Sur CPU, ×2 est plus rapide. Le modèle se télécharge au premier traitement.</div>',
        unsafe_allow_html=True,
    )

with content_column:
    with st.container(border=True):
        st.markdown('<div id="import-image"></div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-heading">01 · Contenu</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-heading">Choisissez votre image</div>',
            unsafe_allow_html=True,
        )
        st.caption("Importez une photo à améliorer · PNG, JPG, WEBP ou BMP")
        uploaded_file = st.file_uploader(
            "Image à améliorer",
            type=["png", "jpg", "jpeg", "webp", "bmp"],
            help="Importez l’image originale, généralement la version de plus faible résolution.",
            label_visibility="collapsed",
        )

        original = None
        if uploaded_file is not None:
            try:
                original = Image.open(uploaded_file).convert("RGB")
            except (UnidentifiedImageError, OSError) as exc:
                st.error(f"Impossible de lire l’image importée : {exc}")

        st.markdown('<div id="resultat-image"></div>', unsafe_allow_html=True)
        if original is not None:
            st.caption(
                f"Image prête · {original.width} × {original.height} px · {scale_label}"
            )
            run_enhancement = st.button(
                "Améliorer mon image",
                type="primary",
                use_container_width=True,
            )
            if run_enhancement:
                try:
                    with st.spinner(
                        f"Amélioration en {scale_label}… Les grandes images peuvent "
                        "prendre plusieurs minutes sur CPU."
                    ):
                        upsampler = get_upsampler(scale, tile)
                        enhanced = enhance_image(original, upsampler)
                except Exception as exc:
                    logger.exception("Image enhancement failed")
                    st.error(f"Le traitement a échoué : {exc}")
                    st.stop()

                st.markdown(
                    '<div class="section-heading">Résultat · Avant / Après</div>',
                    unsafe_allow_html=True,
                )
                before, after = st.columns(2, gap="small")
                with before:
                    st.caption("AVANT")
                    st.image(original, use_container_width=True)
                with after:
                    st.caption(f"APRÈS · ×{scale}")
                    st.image(enhanced, use_container_width=True)

                output = BytesIO()
                enhanced.save(output, format="PNG")
                st.download_button(
                    "Télécharger le résultat · PNG",
                    data=output.getvalue(),
                    file_name="image_amelioree.png",
                    mime="image/png",
                    use_container_width=True,
                    on_click="ignore",
                )

                if reference_file is not None:
                    try:
                        reference = Image.open(reference_file).convert("RGB")
                        if reference.size != enhanced.size:
                            st.warning(
                                "Dimensions incompatibles : la référence fait "
                                f"{reference.width} × {reference.height} px, tandis que "
                                f"le résultat fait {enhanced.width} × {enhanced.height} px."
                            )
                        else:
                            metrics = calculate_metrics(
                                np.asarray(reference), np.asarray(enhanced)
                            )
                            st.markdown(
                                '<div class="section-heading">Évaluation</div>',
                                unsafe_allow_html=True,
                            )
                            metric_psnr, metric_ssim = st.columns(2)
                            metric_psnr.metric("PSNR", f"{metrics['psnr']:.2f} dB")
                            metric_ssim.metric("SSIM", f"{metrics['ssim']:.4f}")
                    except (UnidentifiedImageError, OSError, ValueError) as exc:
                        st.error(f"Impossible d’évaluer la référence : {exc}")
        else:
            st.info("Importez une image pour afficher l’aperçu et lancer l’amélioration.")

st.markdown(
    """
    <footer class="footnote">
      <div class="footer-main">
        <div>
          <div class="footer-brand"><span class="footer-mark">C</span><span>CLAIR</span></div>
          <p class="footer-description">Un atelier de précision pour révéler chaque détail.
          Amélioration d’image assistée par Real-ESRGAN.</p>
        </div>
        <div class="footer-meta">Conçu pour l’image<br>Propulsé par l’IA</div>
      </div>
      <div class="footer-bottom">
        <span>Traitement effectué localement sur cet appareil.</span>
        <span><strong>PSNR · SSIM</strong> — disponibles avec une image de référence.</span>
      </div>
    </footer>
    """,
    unsafe_allow_html=True,
)
