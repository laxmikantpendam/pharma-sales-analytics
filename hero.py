import base64
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent


@st.cache_data
def _b64(name):
    p = ROOT / name
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else None


def hero(title, subtitle, image, height=200):
    """Page header: the project image sits softly in the background on the right."""
    b = _b64(image)
    img = f"url(data:image/jpeg;base64,{b})" if b else "none"
    mask = "linear-gradient(90deg,transparent 0%,#000 45%)"
    box_w = int(height * 1.62)
    css = (
        ".hero{position:relative;overflow:hidden;border-radius:16px;border:1px solid #dce8fb;"
        f"background:#f3f7fe;padding:26px 32px;margin:0 0 1rem 0;min-height:{height}px;"
        "display:flex;align-items:center;}"
        f".hero::before{{content:'';position:absolute;top:0;right:0;bottom:0;width:{box_w}px;"
        "background-image:var(--img);background-repeat:no-repeat;background-position:right center;"
        f"background-size:auto 108%;mix-blend-mode:multiply;-webkit-mask-image:{mask};mask-image:{mask};}}"
        ".hero-body{position:relative;z-index:1;}"
        ".hero-title{font-size:1.9rem;font-weight:700;color:#0f2a4a;line-height:1.2;max-width:60%;}"
        ".hero-sub{color:#46607f;margin-top:.45rem;font-size:.95rem;max-width:58%;}"
        "@media(max-width:700px){.hero-title,.hero-sub{max-width:100%;}"
        ".hero::before{width:100%;opacity:.2;}}"
    )
    html = (
        f"<style>{css}</style>"
        f'<div class="hero" style="--img:{img}"><div class="hero-body">'
        f'<div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div>'
        "</div></div>"
    )
    st.markdown(html, unsafe_allow_html=True)
