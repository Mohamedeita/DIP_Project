"""Streamlit version of the Pixel Lab image processing project."""

from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from image_processing import OPERATIONS, apply_operation


st.set_page_config(page_title="معمل الصور الذكي", page_icon="✳", layout="wide")
MAX_IMAGE_PIXELS = 1_200_000

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --bg:#090d14; --surface:#101720; --line:rgba(175,205,218,.13); --text:#eff5f4; --muted:#8d9ca5; --mint:#b4f36a; --violet:#a991ff; }
    .stApp { direction:rtl; background: radial-gradient(ellipse at 86% 10%, #b4f36a13, transparent 28%), radial-gradient(ellipse at 7% 48%, #755dff13, transparent 25%), #090d14; color:var(--text); font-family:'Cairo','Segoe UI',sans-serif; }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stMainBlockContainer"] { max-width:1120px; padding-top:1rem; padding-bottom:2rem; }
    [data-testid="stVerticalBlock"] { gap: .8rem; }
    .topbar { display:flex; align-items:center; justify-content:space-between; min-height:48px; margin-bottom:8px; padding-bottom:14px; border-bottom:1px solid var(--line); }
    .brand { display:flex; align-items:center; gap:10px; color:var(--text); font:700 18px 'Space Grotesk',sans-serif; letter-spacing:-.07em; }
    .brand em { color:var(--mint); font-style:normal; font-weight:500; }
    .brand-mark { display:grid; width:22px; height:22px; grid-template:repeat(2,1fr)/repeat(2,1fr); gap:2px; transform:rotate(-8deg); }
    .brand-mark i { border-radius:2px; background:var(--mint); }
    .brand-mark i:nth-child(2),.brand-mark i:nth-child(3) { opacity:.45; }
    .course { color:#bdc9ce; font:500 9px 'Space Grotesk',sans-serif; letter-spacing:.13em; }
    .hero { position:relative; display:grid; grid-template-columns:1fr .72fr; align-items:center; min-height:340px; padding:40px 5%; border-bottom:1px solid var(--line); overflow:hidden; }
    .hero-copy { position:relative; z-index:1; animation:rise .7s ease both; }
    .kicker { display:flex; align-items:center; gap:10px; color:var(--mint); font-size:12px; font-weight:600; }
    .kicker:before { width:26px; height:1px; background:var(--mint); content:''; }
    .hero h1 { margin:12px 0 12px; color:var(--text); font-size:clamp(48px,7vw,78px); font-weight:800; line-height:1.15; letter-spacing:-.055em; }
    .hero h1 span { color:var(--mint); }
    .hero p { max-width:410px; margin:0; color:#aab7bc; font-size:13px; line-height:2; }
    .hero-art { position:relative; display:grid; width:min(300px,100%); aspect-ratio:1; place-items:center; justify-self:center; animation:floatin .9s .1s both; }
    .orbit { position:absolute; inset:12%; border:1px solid #b4f36a2e; border-radius:50%; transform:rotateX(64deg) rotate(-25deg); animation:spin 24s linear infinite; }
    .orbit.inner { inset:23%; border-color:#a991ff40; transform:rotateX(66deg) rotate(30deg); animation-direction:reverse; }
    .core { position:relative; display:grid; width:137px; height:137px; place-items:center; border:1px solid #b4f36a55; border-radius:27px; background:linear-gradient(145deg,#17231b,#111820 70%); box-shadow:0 0 70px #b4f36a20,inset 0 0 40px #b4f36a0c; transform:rotate(-8deg); }
    .core-grid { display:grid; width:78px; height:78px; grid-template:repeat(3,1fr)/repeat(3,1fr); gap:4px; }
    .core-grid b { border-radius:4px; background:var(--mint); box-shadow:0 0 14px #b4f36a50; animation:pulse 1.8s ease-in-out infinite alternate; }
    .core-grid b:nth-child(2n) { opacity:.4; animation-delay:-.8s; }
    .core-grid b:nth-child(3n) { background:var(--violet); opacity:.7; }
    .core-label { position:absolute; right:13px; bottom:10px; color:#e6f4d2; font:600 8px 'Space Grotesk',sans-serif; text-align:right; }
    .hero-float { position:absolute; color:#80918f; font:500 8px 'Space Grotesk',sans-serif; letter-spacing:.12em; }
    .hero-float.a { top:15%; right:3%; }.hero-float.b { bottom:13%; left:6%; color:var(--mint); }
    .workspace-head { display:flex; align-items:end; justify-content:space-between; margin:35px 0 8px; }
    .eyebrow { color:var(--mint); font:500 9px 'Space Grotesk',sans-serif; letter-spacing:.13em; }
    .workspace-head h2,.result-head h2 { margin:2px 0 0; color:var(--text); font-size:25px; font-weight:700; }
    .workspace-head p { margin:0 0 4px; color:var(--muted); font-size:11px; }
    .panel { height:100%; padding:20px 21px; border:1px solid var(--line); border-radius:14px; background:linear-gradient(145deg,rgba(19,28,37,.96),rgba(14,20,28,.96)); }
    [data-testid="stVerticalBlockBorderWrapper"] { padding:20px 21px; border-color:var(--line)!important; border-radius:14px!important; background:linear-gradient(145deg,rgba(19,28,37,.96),rgba(14,20,28,.96)); }
    .panel-head { display:flex; align-items:center; gap:10px; margin-bottom:15px; }
    .step { display:grid; width:31px; height:31px; place-items:center; border:1px solid #b4f36a3b; border-radius:8px; color:var(--mint); background:#b4f36a0b; font:600 10px 'Space Grotesk',sans-serif; }
    .micro { color:#81918e; font:500 8px 'Space Grotesk',sans-serif; letter-spacing:.13em; }
    .panel-head h3 { margin:1px 0 0; color:var(--text); font-size:14px; }
    [data-testid="stFileUploader"] { padding:14px; border:1px dashed #46574e; border-radius:11px; background:radial-gradient(ellipse at 50% 100%,#b4f36a0d,transparent 67%),#0e151b; transition:border-color .2s,background .2s; }
    [data-testid="stFileUploader"]:hover { border-color:var(--mint); background-color:#121c1b; }
    [data-testid="stFileUploader"] section { border:0; background:transparent; }
    [data-testid="stFileUploader"] small { color:var(--muted); }
    [data-testid="stFileUploaderDropzoneInstructions"] div { color:#dce6e2; font-family:'Cairo',sans-serif; }
    [data-testid="stFileUploaderDropzone"] button { min-height:36px; border:1px solid #b4f36a40; border-radius:7px; color:var(--mint); background:#b4f36a12; }
    [data-testid="stFileUploaderDropzone"] button:hover { border-color:var(--mint); color:var(--mint); }
    .hint { margin-top:10px; color:#93a1a3; font-size:10px; }.hint b { color:var(--mint); }
    .stSelectbox label,.stNumberInput label { color:#aab7b9 !important; font-size:11px !important; }
    [data-baseweb="select"] > div,[data-testid="stNumberInput"] input { border-color:#34413f !important; border-radius:8px !important; color:var(--text) !important; background:#0d141b !important; }
    [data-testid="stNumberInput"] button { border-color:#34413f !important; color:var(--mint) !important; background:#0d141b !important; }
    [data-testid="stExpander"] { border:0 !important; border-top:1px solid var(--line) !important; border-radius:0 !important; }
    [data-testid="stExpander"] summary { color:#bbc4c5 !important; font-size:11px; }
    [data-testid="stButton"] button,[data-testid="stDownloadButton"] button { min-height:43px; border:1px solid #b4f36a60; border-radius:8px; color:#10160d; background:var(--mint); font-family:'Cairo',sans-serif; font-weight:800; transition:transform .2s,box-shadow .2s; }
    [data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover { border-color:var(--mint); color:#10160d; background:#c8ff88; transform:translateY(-2px); box-shadow:0 8px 22px #b4f36a28; }
    [data-testid="stDownloadButton"] button { color:var(--mint); background:#b4f36a0c; }
    .result-head { display:flex; align-items:end; justify-content:space-between; margin:39px 0 12px; }
    .result-head h2 { font-size:26px; }.result-head p { margin:2px 0 0; color:var(--muted); font-size:11px; }
    .image-title { display:flex; justify-content:space-between; padding:9px 12px; border:1px solid var(--line); border-bottom:0; border-radius:10px 10px 0 0; color:#aeb9ba; background:#0d131a; font:500 8px 'Space Grotesk',sans-serif; letter-spacing:.1em; }
    [data-testid="stImage"] { overflow:hidden; border:1px solid var(--line); border-radius:0 0 10px 10px; background:#0a1016; }
    [data-testid="stImage"] img { max-height:430px; object-fit:contain; }
    .footer { display:flex; justify-content:space-between; align-items:center; margin-top:35px; padding:18px 0; border-top:1px solid var(--line); color:#748186; font-size:9px; }
    .footer strong { color:var(--mint); font:600 12px 'Space Grotesk',sans-serif; }
    @keyframes rise { from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)} }
    @keyframes floatin { from{opacity:0;transform:translateY(8px) scale(.93)}to{opacity:1;transform:translateY(0) scale(1)} }
    @keyframes spin { to{transform:rotateX(64deg) rotate(335deg)} }
    @keyframes pulse { from{transform:scale(.78)}to{transform:scale(1)} }
    @media(max-width:700px){[data-testid="stMainBlockContainer"]{padding-left:1rem;padding-right:1rem}.hero{min-height:280px;grid-template-columns:1fr .65fr;padding:28px 2%}.hero h1{font-size:clamp(43px,9vw,62px)}.core{width:105px;height:105px}.core-grid{width:62px;height:62px}.workspace-head h2{font-size:22px}}
    @media(max-width:480px){.course{font-size:7px;letter-spacing:.08em}.hero{grid-template-columns:1fr .52fr}.hero-art{width:130%;margin-left:-12px}.hero h1{font-size:43px}.hero p{font-size:11px}.workspace-head p{max-width:100px;text-align:left}.footer span:last-child{display:none}}
    @media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
    </style>
    <div class="topbar"><div class="brand"><span class="brand-mark"><i></i><i></i><i></i><i></i></span><span>PIXEL<em>LAB</em></span></div><div class="course">DIGITAL IMAGE PROCESSING</div></div>
    <section class="hero"><div class="hero-copy"><div class="kicker">أدوات معالجة الصور الرقمية</div><h1>كل بكسل<br><span>له حكاية.</span></h1><p>جرّب الخوارزميات بنفسك. ارفع صورة، اختار التأثير، وشوف المعالجة وهي بتحوّل النتيجة قدامك.</p></div><div class="hero-art" aria-hidden="true"><div class="orbit"></div><div class="orbit inner"></div><div class="core"><div class="core-grid"><b></b><b></b><b></b><b></b><b></b><b></b><b></b><b></b><b></b></div><span class="core-label">RGB<br>→ LAB</span></div><span class="hero-float a">FILTER / 01</span><span class="hero-float b">PIXEL LAB </span></div></section>
    """,
    unsafe_allow_html=True,
)


def param_controls(operation, image_shape):
    params = {
        "threshold": 128, "amount": 35, "gamma": 1.5, "size": 3,
        "sigma": 1.0, "cutoff": 30.0, "strength": 1.0,
        "seed_x": image_shape[1] // 2 if image_shape else 0,
        "seed_y": image_shape[0] // 2 if image_shape else 0,
        "neighbors": 3,
    }
    fields = {
        "binary": ["threshold"], "edge_segmentation": ["threshold"],
        "brighter": ["amount"], "darker": ["amount"], "gamma": ["gamma"],
        "average": ["size"], "median": ["size"], "gaussian": ["size", "sigma"],
        "ideal_low": ["cutoff"], "ideal_high": ["cutoff"],
        "gaussian_low": ["cutoff"], "gaussian_high": ["cutoff"],
        "sharpen": ["strength"], "knn_segmentation": ["seed_x", "seed_y", "neighbors"],
    }.get(operation, [])
    if not fields:
        return params

    labels = {
        "threshold": "قيمة العتبة", "amount": "مقدار الإضاءة", "gamma": "Gamma",
        "size": "حجم الفلتر (فردي)", "sigma": "Sigma", "cutoff": "Cutoff",
        "strength": "قوة الحدة", "seed_x": "نقطة الجسم X", "seed_y": "نقطة الجسم Y",
        "neighbors": "عدد الجيران K",
    }
    with st.expander("ظبط الإعدادات المتقدمة"):
        cols = st.columns(min(3, len(fields)))
        for index, field in enumerate(fields):
            with cols[index % len(cols)]:
                if field == "threshold":
                    params[field] = st.number_input(labels[field], 0, 255, 128, key=f"p_{field}")
                elif field == "amount":
                    params[field] = st.number_input(labels[field], 1, 120, 35, key=f"p_{field}")
                elif field == "gamma":
                    params[field] = st.number_input(labels[field], 0.1, 5.0, 1.5, 0.1, key=f"p_{field}")
                elif field == "size":
                    params[field] = st.select_slider(labels[field], options=[3, 5, 7, 9, 11, 13, 15], value=3, key=f"p_{field}")
                elif field == "sigma":
                    params[field] = st.number_input(labels[field], 0.1, 5.0, 1.0, 0.1, key=f"p_{field}")
                elif field == "cutoff":
                    params[field] = st.number_input(labels[field], 1.0, 250.0, 30.0, 1.0, key=f"p_{field}")
                elif field == "strength":
                    params[field] = st.number_input(labels[field], 0.0, 5.0, 1.0, 0.1, key=f"p_{field}")
                elif field in ("seed_x", "seed_y"):
                    max_value = max(0, (image_shape[1] - 1) if field == "seed_x" else (image_shape[0] - 1)) if image_shape else 0
                    params[field] = st.number_input(labels[field], 0, max_value, params[field], key=f"p_{field}")
                else:
                    params[field] = st.number_input(labels[field], 1, 7, 3, key=f"p_{field}")
    return params


st.markdown('<div class="workspace-head"><div><div class="eyebrow">01 / WORKSPACE</div><h2>ابدأ من هنا</h2></div><p>خطوتين، ونتيجة تستاهل.</p></div>', unsafe_allow_html=True)
left, right = st.columns([0.93, 1.07], gap="medium")
with left:
    with st.container(border=True):
        st.markdown('<div class="panel-head"><span class="step">01</span><div><div class="micro">SOURCE IMAGE</div><h3>الصورة الأصلية</h3></div></div>', unsafe_allow_html=True)
        upload = st.file_uploader("ارفع JPG أو PNG", type=["jpg", "jpeg", "png"], label_visibility="collapsed", key="source_image")
        st.markdown('<div class="hint"><b>✦</b> تشتغل الصور الملونة والرمادية تلقائيًا</div>', unsafe_allow_html=True)
        sample_path = Path(__file__).parent / "static" / "sample_image.png"
        if sample_path.exists():
            st.download_button("↓  نزّل صورة جاهزة للتجربة", sample_path.read_bytes(), "pixel-lab-sample.png", "image/png", key="sample_download")

with right:
    with st.container(border=True):
        st.markdown('<div class="panel-head"><span class="step">02</span><div><div class="micro">PICK YOUR EFFECT</div><h3>اختار المعالجة</h3></div></div>', unsafe_allow_html=True)
        operation = st.selectbox("إيه النتيجة اللي عايز توصل لها؟", list(OPERATIONS), format_func=lambda key: OPERATIONS[key][0], key="operation")
        source_array = None
        image_shape = None
        if upload is not None:
            try:
                uploaded_image = Image.open(upload)
                uploaded_image.load()
                original_width, original_height = uploaded_image.size
                original_pixels = original_width * original_height
                if original_pixels > MAX_IMAGE_PIXELS:
                    scale = (MAX_IMAGE_PIXELS / original_pixels) ** 0.5
                    resized = (max(1, round(original_width * scale)), max(1, round(original_height * scale)))
                    uploaded_image = uploaded_image.resize(resized, Image.Resampling.LANCZOS)
                    st.info(f"صغرنا الصورة تلقائيا من {original_width}×{original_height} إلى {resized[0]}×{resized[1]} بكسل عشان المعالجة تشتغل بسلاسة.")
                if uploaded_image.mode in ("1", "L", "I", "I;16"):
                    source_array = np.asarray(uploaded_image.convert("L"), dtype=np.uint8)
                else:
                    source_array = np.asarray(uploaded_image.convert("RGB"), dtype=np.uint8)
                image_shape = source_array.shape[:2]
            except (UnidentifiedImageError, OSError):
                st.error("مش قادر أقرأ الملف. جرّب صورة JPG أو PNG سليمة.")
        params = param_controls(operation, image_shape)
    run = st.button("طبق المعالجة", type="primary", width="stretch")

    if run:
        if source_array is None:
            st.session_state.pop("pixel_lab_result", None)
            st.error("ارفع صورة الأول، وبعدها طبّق المعالجة.")
        else:
            with st.spinner("جاري تطبيق الخوارزمية..."):
                try:
                    result_array = apply_operation(source_array, operation, params)
                    st.session_state["pixel_lab_result"] = (source_array.copy(), result_array, operation)
                except (ValueError, KeyError, TypeError) as exc:
                    st.error(f"حصلت مشكلة أثناء المعالجة: {exc}")


if "pixel_lab_result" in st.session_state:
    original, result, result_operation = st.session_state["pixel_lab_result"]
    st.markdown(f'<div class="result-head"><div><div class="eyebrow">02 / THE TRANSFORMATION</div><h2>النتيجة ✳</h2><p>اتنفّذت معالجة <strong>{OPERATIONS[result_operation][0]}</strong> بنجاح.</p></div></div>', unsafe_allow_html=True)
    col_before, col_after = st.columns(2, gap="medium")
    with col_before:
        st.markdown('<div class="image-title"><span>ORIGINAL</span><span>قبل المعالجة</span></div>', unsafe_allow_html=True)
        st.image(original, width="stretch")
    with col_after:
        st.markdown('<div class="image-title"><span>PROCESSED</span><span>بعد المعالجة</span></div>', unsafe_allow_html=True)
        st.image(result, width="stretch")
    buffer = BytesIO()
    Image.fromarray(result).save(buffer, format="PNG")
    st.download_button("↓  نزّل الصورة الناتجة", buffer.getvalue(), f"pixel_lab_{result_operation}.png", "image/png", key="result_download")

st.markdown('<div class="footer"><strong>PIXEL<span style="color:#eff5f4;font-weight:500">LAB</span></strong><a href="https://www.linkedin.com/in/mohamed-eita-581187371" target="_blank" style="color:#b4f36a;font-size:16px;font-weight:700;text-decoration:none">Created by Mohamed Eita ↗</a><span style="font-size:14px">معالجة ذكية، بكسل بكسل.</span></div>', unsafe_allow_html=True)
