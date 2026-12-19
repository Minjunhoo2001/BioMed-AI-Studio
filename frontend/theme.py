"""Static presentation only. No user/model data is inserted into HTML."""
from pathlib import Path
import streamlit as st

def apply_theme():
    css = Path(__file__).with_name("studio.css").read_text(encoding="utf-8")
    st.markdown("<style>" + css + "</style>", unsafe_allow_html=True)

def brand():
    st.sidebar.markdown(
        '<div class="biomed-brand"><div class="biomed-mark" aria-hidden="true"></div>'
        '<div><strong>BioMed</strong><span>AI Studio</span></div></div>'
        '<div class="biomed-version">v1.0-rc8.2 · Research workspace</div>',
        unsafe_allow_html=True
    )
