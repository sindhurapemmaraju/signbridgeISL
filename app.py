"""SignBridge AI - Two-Way Indian Sign Language Communication Platform."""

from __future__ import annotations

import base64
import hashlib
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import DATASET_DIR, SIGN_VIDEOS_DIR
from src.data_preprocessing import (
    NUM_FRAMES,
    NUM_FEATURES,
    build_sequence_tensor,
    extract_frame_features,
    extract_video_features,
)
from src.hand_landmarks import create_hand_landmarker, draw_landmarks_from_features
from src.sign_prediction import SignPrediction, SignPredictor
from src.speech_to_text import (
    list_input_microphones,
    record_and_transcribe_microphone,
    transcribe_audio_bytes,
)
from src.text_to_sign import (
    load_sign_vocabulary,
    translate_text_to_signs,
)
from src.text_to_speech import synthesize_speech_wav

st.set_page_config(
    page_title="SignBridge AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --sb-canvas: #FAF8F4;
    --sb-surface: #FFFFFF;
    --sb-surface-muted: #F2EEE7;
    --sb-border: #E6E1D8;
    --sb-border-strong: #D5CEC2;
    --sb-ink: #14212B;
    --sb-ink-soft: #4B5A65;
    --sb-ink-muted: #6C7982;
    --sb-teal: #0E6E73;
    --sb-teal-dark: #0A565A;
    --sb-teal-soft: #E4F1F1;
    --sb-clay: #C26D4F;
    --sb-clay-soft: #F7EAE4;
    --sb-amber: #B27B26;
    --sb-amber-soft: #FBF4E6;
    --sb-ocean: #13222B;
    --sb-ocean-line: #213542;
    --sb-shadow-sm: 0 2px 10px rgba(20, 33, 43, 0.04);
    --sb-shadow-md: 0 10px 30px rgba(20, 33, 43, 0.06);
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--sb-ink);
}

.stApp {
    background-color: var(--sb-canvas);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 1.75rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Smooth page fade & slide motion */
@keyframes sbFadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes sbSlideIn {
    from { opacity: 0; transform: translateX(-14px); }
    to { opacity: 1; transform: translateX(0); }
}

@keyframes sbWaveDrift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes sbDotFloat {
    0%, 100% { background-position: 0 0, 14px 14px; }
    50% { background-position: 8px 4px, 22px 18px; }
}

/* Sidebar — Quiet Deep Ocean */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #13222B 0%, #0F1C24 100%);
    border-right: 1px solid var(--sb-ocean-line);
}
section[data-testid="stSidebar"] * {
    color: #E7ECEF;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(231, 236, 239, 0.1);
}
section[data-testid="stSidebar"] .stButton > button {
    border-radius: 10px;
    font-weight: 500;
    font-size: 0.9rem;
    border: 1px solid transparent;
    padding: 0.58rem 0.9rem;
    text-align: left;
    justify-content: flex-start;
    transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1);
    letter-spacing: -0.005em;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: transparent;
    color: #BFD0D8;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background: rgba(228, 241, 241, 0.09);
    color: #FFFFFF;
    transform: translateX(5px);
    border-left: 2px solid #73B3B0;
}
section[data-testid="stSidebar"] .stButton > button:active {
    transform: translateX(3px) scale(0.985);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0E6E73 0%, #128187 100%);
    color: #FFFFFF;
    font-weight: 600;
    box-shadow: 0 4px 14px rgba(14, 110, 115, 0.3);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #0A565A 0%, #0E6E73 100%);
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #B4C6CE !important;
}
section[data-testid="stSidebar"] [data-baseweb="checkbox"] span {
    color: #E7ECEF !important;
}

.sb-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.25rem 0.2rem 1.05rem 0.2rem;
    border-bottom: 1px solid rgba(231, 236, 239, 0.1);
    margin-bottom: 0.9rem;
}
.sb-brand-mark {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, rgba(14, 110, 115, 0.32), rgba(194, 109, 79, 0.22));
    border: 1px solid rgba(115, 179, 176, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.sb-brand-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.sb-brand-sub {
    font-size: 0.71rem;
    color: #8CA6B2 !important;
    letter-spacing: 0.02em;
    margin-top: 0.1rem;
}
.sb-sidebar-foot {
    margin-top: 1.6rem;
    padding: 0.75rem 0.85rem;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(231, 236, 239, 0.08);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.76rem;
    color: #A8BDC7 !important;
}

/* Page Header */
.page-header {
    padding-bottom: 1rem;
    border-bottom: 1px solid var(--sb-border);
    margin-bottom: 1.55rem;
    animation: sbSlideIn 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.page-eyebrow {
    font-size: 0.71rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--sb-teal);
    margin-bottom: 0.35rem;
}
.page-title {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 2.35rem;
    font-weight: 400;
    color: var(--sb-ink);
    letter-spacing: -0.015em;
    line-height: 1.1;
    margin: 0;
}
.page-subtitle {
    margin: 0.4rem 0 0 0;
    font-size: 0.94rem;
    color: var(--sb-ink-soft);
    line-height: 1.5;
}

/* Workspace Home Banner with subtle ambient dot field */
.home-banner {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 86% 24%, rgba(194, 109, 79, 0.22), transparent 46%),
        radial-gradient(circle at 18% 85%, rgba(94, 194, 190, 0.22), transparent 52%),
        linear-gradient(128deg, #13222B 0%, #103A40 52%, #0E6E73 100%);
    background-size: 160% 160%;
    animation: sbFadeUp 0.45s ease both, sbWaveDrift 18s ease-in-out infinite;
    border-radius: 20px;
    padding: 2.3rem 2.5rem;
    margin-bottom: 1.75rem;
    color: #FFFFFF;
    box-shadow: 0 18px 40px rgba(19, 34, 43, 0.12);
}
.home-banner::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        radial-gradient(rgba(255, 255, 255, 0.16) 1.25px, transparent 1.25px),
        radial-gradient(rgba(94, 194, 190, 0.14) 1px, transparent 1px);
    background-size: 28px 28px;
    background-position: 0 0, 14px 14px;
    animation: sbDotFloat 14s ease-in-out infinite;
    pointer-events: none;
    mask-image: linear-gradient(105deg, rgba(0, 0, 0, 0.12) 0%, rgba(0, 0, 0, 0.85) 100%);
    -webkit-mask-image: linear-gradient(105deg, rgba(0, 0, 0, 0.12) 0%, rgba(0, 0, 0, 0.85) 100%);
}
.home-banner-inner {
    position: relative;
    z-index: 1;
}
.home-banner h1 {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 2.75rem;
    font-weight: 400;
    margin: 0;
    color: #FFFFFF;
    letter-spacing: -0.015em;
    line-height: 1.08;
}
.home-banner h1 em {
    font-style: italic;
    color: #F3CFC2;
}
.home-banner p {
    margin: 0.75rem 0 0 0;
    font-size: 0.97rem;
    line-height: 1.55;
    color: rgba(233, 241, 242, 0.86);
    max-width: 560px;
}

/* Clean Elevated Cards */
.clean-card {
    position: relative;
    overflow: hidden;
    background: var(--sb-surface);
    border: 1px solid var(--sb-border);
    border-radius: 16px;
    padding: 1.45rem 1.5rem;
    margin-bottom: 0.75rem;
    box-shadow: var(--sb-shadow-sm);
    transition: transform 0.34s cubic-bezier(0.22, 1, 0.36, 1),
                border-color 0.28s ease,
                box-shadow 0.34s cubic-bezier(0.22, 1, 0.36, 1);
    animation: sbFadeUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.clean-card::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 3px;
    background: linear-gradient(90deg, #0E6E73, #73B3B0);
    transform: scaleX(0);
    transform-origin: left center;
    transition: transform 0.38s cubic-bezier(0.22, 1, 0.36, 1);
}
.clean-card.clay-accent::after {
    background: linear-gradient(90deg, #C26D4F, #E0A28A);
}
.clean-card:hover {
    transform: translateY(-5px);
    border-color: rgba(14, 110, 115, 0.38);
    box-shadow: 0 18px 36px rgba(20, 33, 43, 0.08);
}
.clean-card:hover::after {
    transform: scaleX(1);
}
.clean-card-icon {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: var(--sb-teal-soft);
    color: var(--sb-teal);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 1rem;
    transition: background-color 0.28s ease, color 0.28s ease, transform 0.32s cubic-bezier(0.22, 1, 0.36, 1);
}
.clean-card-icon.clay {
    background: var(--sb-clay-soft);
    color: var(--sb-clay);
}
.clean-card:hover .clean-card-icon {
    transform: translateY(-2px) scale(1.07) rotate(-2deg);
    background: var(--sb-teal);
    color: #FFFFFF;
}
.clean-card:hover .clean-card-icon.clay {
    background: var(--sb-clay);
    color: #FFFFFF;
}
.clean-card-label {
    font-size: 0.71rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--sb-teal);
    margin-bottom: 0.32rem;
}
.clean-card-label.clay {
    color: var(--sb-clay);
}
.clean-card h3 {
    margin: 0;
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--sb-ink);
    letter-spacing: -0.015em;
}
.clean-card p {
    margin: 0.45rem 0 0 0;
    font-size: 0.87rem;
    line-height: 1.55;
    color: var(--sb-ink-soft);
}

/* Vocabulary Chips */
.vocab-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    margin-top: 0.4rem;
}
.vocab-chip {
    display: inline-flex;
    align-items: center;
    background: var(--sb-surface);
    border: 1px solid var(--sb-border);
    color: var(--sb-ink);
    font-size: 0.87rem;
    font-weight: 500;
    padding: 0.48rem 1rem;
    border-radius: 999px;
    text-transform: capitalize;
    box-shadow: 0 1px 2px rgba(20, 33, 43, 0.03);
    transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1),
                border-color 0.22s ease,
                background-color 0.22s ease,
                color 0.22s ease,
                box-shadow 0.26s ease;
}
.vocab-chip:hover {
    border-color: var(--sb-teal);
    background: var(--sb-teal-soft);
    color: var(--sb-teal-dark);
    transform: translateY(-2px);
    box-shadow: 0 6px 14px rgba(14, 110, 115, 0.12);
}

/* Status & Prediction Output */
.status-line {
    background: var(--sb-surface);
    border: 1px solid var(--sb-border);
    border-left: 3px solid var(--sb-teal);
    border-radius: 12px;
    padding: 0.72rem 0.95rem;
    font-size: 0.86rem;
    color: var(--sb-ink-soft);
    margin-bottom: 0.95rem;
    box-shadow: var(--sb-shadow-sm);
}
.result-panel {
    background: var(--sb-surface);
    border: 1px solid var(--sb-border);
    border-top: 4px solid var(--sb-teal);
    border-radius: 16px;
    padding: 1.55rem 1.5rem;
    margin-bottom: 0.9rem;
    box-shadow: var(--sb-shadow-md);
    animation: sbFadeUp 0.35s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.result-panel-warn {
    border-top-color: var(--sb-amber);
    background: linear-gradient(180deg, var(--sb-amber-soft) 0%, #FFFFFF 42%);
}
.result-caption {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--sb-teal);
}
.result-panel-warn .result-caption {
    color: var(--sb-amber);
}
.result-word {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 3rem;
    font-weight: 400;
    color: var(--sb-ink);
    text-transform: capitalize;
    margin: 0.15rem 0 0.3rem 0;
    line-height: 1.05;
    letter-spacing: -0.01em;
}
.result-meta {
    font-size: 0.88rem;
    color: var(--sb-ink-soft);
}

/* Sign Video Cards */
.video-label-bar {
    background: var(--sb-surface);
    border: 1px solid var(--sb-border);
    border-bottom: none;
    border-radius: 12px 12px 0 0;
    padding: 0.6rem 0.9rem;
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--sb-ink);
    text-transform: capitalize;
}
div[data-testid="stVideo"] video {
    border-radius: 0 0 12px 12px;
    border: 1px solid var(--sb-border);
}

.section-heading {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--sb-ink-muted);
    margin-bottom: 0.6rem;
}

/* Native Streamlit Controls Polish */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.9rem;
    border: 1px solid var(--sb-border-strong);
    padding: 0.52rem 1rem;
    transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1),
                background-color 0.22s ease,
                border-color 0.22s ease,
                color 0.22s ease,
                box-shadow 0.26s ease;
}
.stButton > button:active {
    transform: translateY(0) scale(0.985) !important;
}
.stButton > button[kind="secondary"] {
    background: var(--sb-surface);
    color: var(--sb-ink);
}
.stButton > button[kind="secondary"]:hover {
    border-color: var(--sb-teal);
    color: var(--sb-teal-dark);
    background: var(--sb-teal-soft);
    transform: translateY(-2px);
    box-shadow: 0 6px 14px rgba(14, 110, 115, 0.1);
}
.stButton > button[kind="primary"] {
    background: var(--sb-teal);
    border-color: var(--sb-teal);
    color: #FFFFFF;
    box-shadow: 0 4px 12px rgba(14, 110, 115, 0.2);
}
.stButton > button[kind="primary"]:hover {
    background: var(--sb-teal-dark);
    border-color: var(--sb-teal-dark);
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(14, 110, 115, 0.28);
}

/* Progress bar in turquoise */
div[data-testid="stProgress"] > div > div > div {
    background: linear-gradient(90deg, #0E6E73 0%, #58A8A5 100%) !important;
    border-radius: 999px;
}
div[data-testid="stProgress"] > div > div {
    background: var(--sb-surface-muted) !important;
    border-radius: 999px;
}

/* Bordered containers & expanders */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--sb-surface);
    border: 1px solid var(--sb-border) !important;
    border-radius: 16px !important;
    box-shadow: var(--sb-shadow-sm);
}
div[data-testid="stExpander"] {
    background: var(--sb-surface);
    border: 1px solid var(--sb-border) !important;
    border-radius: 14px !important;
}
div[data-testid="stTextInput"] input {
    background: var(--sb-canvas);
    border: 1px solid var(--sb-border-strong);
    border-radius: 10px;
    padding: 0.65rem 0.9rem;
    color: var(--sb-ink);
}
div[data-testid="stTextInput"] input:focus {
    border-color: var(--sb-teal);
    box-shadow: 0 0 0 3px rgba(14, 110, 115, 0.14);
}
button[data-baseweb="tab"] {
    font-weight: 600;
    color: var(--sb-ink-soft);
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--sb-teal) !important;
}

@media (max-width: 768px) {
    .home-banner {
        padding: 1.6rem 1.4rem;
    }
    .home-banner h1 {
        font-size: 2.1rem;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }
}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)

LANDING_PAGE_CSS = """
<style>
section[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: none !important;
}
.block-container {
    max-width: 100% !important;
    padding: 0 1.5rem 2.5rem 1.5rem !important;
}
</style>
"""

# Minimal geometric SVG icons (stroke-based, accessible, calm)
ICON_BRAND = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#8CD3CF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 15c2.2-5.5 6.4-8.5 11.5-8.5"/><path d="M8.5 17.5c1.8-4 5-6.2 9.5-6.2"/><circle cx="18" cy="11.3" r="1.7" fill="#C26D4F" stroke="none"/><circle cx="5.2" cy="15.2" r="1.5" fill="#8CD3CF" stroke="none"/></svg>"""
ICON_HAND = """<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 11V6a2 2 0 0 0-4 0v5"/><path d="M14 10V4a2 2 0 0 0-4 0v6"/><path d="M10 10.5V6a2 2 0 0 0-4 0v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>"""
ICON_TEXT = """<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7V5h16v2"/><path d="M12 5v14"/><path d="M9 19h6"/><path d="M16.5 14.5c1.5-.8 2.8-.2 3.5.8"/></svg>"""
ICON_MIC = """<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 10a7 7 0 0 0 14 0"/><path d="M12 17v4"/><path d="M8 21h8"/></svg>"""

PAGES = [
    "Home",
    "Sign to Speech",
    "Text to Sign",
    "Voice to Sign",
    "About",
]


@st.cache_resource(show_spinner="Loading...")
def get_predictor() -> SignPredictor:
    """Load the 136-feature experimental SignBridge CNN and label mapping once."""
    return SignPredictor()


@st.cache_resource(show_spinner="Preparing hand tracking...")
def get_hand_landmarker():
    """Initialize MediaPipe HandLandmarker once per session."""
    return create_hand_landmarker()


BROWSER_CAM_HTML = """
<div class="bcam-root">
  <div class="bcam-stage">
    <video id="bcam-video" autoplay playsinline muted></video>
    <div id="bcam-guide" class="bcam-guide"></div>
    <div id="bcam-badge" class="bcam-badge">Camera Off</div>
  </div>
  <div class="bcam-controls">
    <button id="bcam-toggle" class="bcam-btn bcam-btn-sec" type="button">Enable Camera</button>
    <button id="bcam-capture" class="bcam-btn bcam-btn-pri" type="button" disabled>Capture Sign (2s)</button>
  </div>
  <div id="bcam-status" class="bcam-status">Click Enable Camera to allow browser webcam access.</div>
</div>
"""

BROWSER_CAM_CSS = """
.bcam-root {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: #FFFFFF;
  border: 1px solid #E6E1D8;
  border-radius: 16px;
  padding: 14px;
  box-shadow: 0 4px 18px rgba(20, 33, 43, 0.045);
}
.bcam-stage {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  background: #13222B;
  border-radius: 12px;
  overflow: hidden;
}
#bcam-video {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transform: scaleX(-1);
  display: block;
}
.bcam-guide {
  position: absolute;
  left: 15%;
  top: 15%;
  width: 70%;
  height: 80%;
  border: 1.5px dashed rgba(140, 211, 207, 0.65);
  border-radius: 10px;
  pointer-events: none;
  box-sizing: border-box;
}
.bcam-badge {
  position: absolute;
  top: 12px;
  left: 12px;
  background: rgba(19, 34, 43, 0.82);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  color: #F4F7F7;
  font-size: 12px;
  font-weight: 600;
  padding: 5px 11px;
  border-radius: 999px;
  border: 1px solid rgba(140, 211, 207, 0.28);
  letter-spacing: 0.01em;
}
.bcam-controls {
  display: flex;
  gap: 10px;
  margin-top: 12px;
}
.bcam-btn {
  flex: 1;
  border: none;
  border-radius: 10px;
  padding: 10px 14px;
  font-size: 13.5px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1);
  font-family: inherit;
}
.bcam-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.bcam-btn-sec {
  background: #F2EEE7;
  color: #14212B;
  border: 1px solid #D5CEC2;
}
.bcam-btn-sec:hover:not(:disabled) {
  background: #E4F1F1;
  border-color: #0E6E73;
  color: #0A565A;
}
.bcam-btn-pri {
  background: #0E6E73;
  color: #FFFFFF;
  box-shadow: 0 3px 10px rgba(14, 110, 115, 0.22);
}
.bcam-btn-pri:hover:not(:disabled) {
  background: #0A565A;
  transform: translateY(-1px);
}
.bcam-status {
  margin-top: 9px;
  font-size: 12.5px;
  color: #4B5A65;
  line-height: 1.45;
}
"""

BROWSER_CAM_JS = """
export default function(component) {
  const { setTriggerValue, parentElement, data } = component;
  const video = parentElement.querySelector('#bcam-video');
  const toggleBtn = parentElement.querySelector('#bcam-toggle');
  const captureBtn = parentElement.querySelector('#bcam-capture');
  const badge = parentElement.querySelector('#bcam-badge');
  const statusEl = parentElement.querySelector('#bcam-status');
  const guideEl = parentElement.querySelector('#bcam-guide');

  if (guideEl) {
    guideEl.style.display = (data && data.show_guide === false) ? 'none' : 'block';
  }

  let stream = video.srcObject || null;
  let capturing = false;
  const canvas = document.createElement('canvas');
  canvas.width = 720;
  canvas.height = 405;
  const ctx = canvas.getContext('2d');

  if (stream) {
    toggleBtn.textContent = 'Disable Camera';
    captureBtn.disabled = false;
    badge.textContent = 'Camera Ready';
    statusEl.textContent = 'Camera active. Sit back so both hands fit inside the guide box, then click Capture.';
  }

  async function startCamera() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false
      });
      video.srcObject = stream;
      await video.play();
      toggleBtn.textContent = 'Disable Camera';
      captureBtn.disabled = false;
      badge.textContent = 'Camera Ready';
      statusEl.textContent = 'Sit back so upper torso and both hands fit inside the guide box, then click Capture.';
    } catch (err) {
      badge.textContent = 'Permission Denied';
      statusEl.textContent = 'Camera access failed: ' + (err && err.message ? err.message : err);
    }
  }

  function stopCamera() {
    const active = stream || video.srcObject;
    if (active) {
      active.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    video.srcObject = null;
    toggleBtn.textContent = 'Enable Camera';
    captureBtn.disabled = true;
    badge.textContent = 'Camera Off';
    statusEl.textContent = 'Camera stopped.';
  }

  toggleBtn.onclick = () => {
    if (stream || video.srcObject) {
      stopCamera();
    } else {
      startCamera();
    }
  };

  captureBtn.onclick = async () => {
    const active = stream || video.srcObject;
    if (!active || capturing) return;
    stream = active;
    capturing = true;
    captureBtn.disabled = true;
    const mirror = Boolean(data && data.mirror);

    // Match native webcam aspect ratio up to 720px wide (fast upload, clear hands)
    const vw = video.videoWidth || 720;
    const vh = video.videoHeight || 405;
    const scale = Math.min(1, 720 / vw);
    canvas.width = Math.round(vw * scale);
    canvas.height = Math.round(vh * scale);

    for (let s = 2; s >= 1; s--) {
      badge.textContent = `Get Ready (${s})`;
      statusEl.textContent = `Move both hands into view... starting in ${s}s`;
      await new Promise((r) => setTimeout(r, 700));
    }

    const totalFrames = 30;
    const frames = [];

    for (let i = 0; i < totalFrames; i++) {
      ctx.save();
      if (mirror) {
        ctx.translate(canvas.width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      ctx.restore();
      frames.push(canvas.toDataURL('image/jpeg', 0.80));
      badge.textContent = `Capturing ${i + 1}/${totalFrames}`;
      statusEl.textContent = `Recording sign (${i + 1}/${totalFrames})...`;
      await new Promise((r) => setTimeout(r, 65));
    }

    badge.textContent = 'Analyzing...';
    statusEl.textContent = 'Analyzing sign...';
    setTriggerValue('frames', frames);
    capturing = false;
    captureBtn.disabled = false;
    badge.textContent = 'Camera Ready';
  };

  return () => {
    // Only stop webcam when the host element actually unmounts from the page
    const hostNode = parentElement && (parentElement.host || parentElement);
    if (!hostNode || !hostNode.isConnected) {
      stopCamera();
    }
  };
}
"""

_browser_cam_component = st.components.v2.component(
    "signbridge_browser_camera",
    html=BROWSER_CAM_HTML,
    css=BROWSER_CAM_CSS,
    js=BROWSER_CAM_JS,
)


LANDING_HERO_HTML = """
<div class="sbl-page">
  <section class="sbl-hero" id="sbl-hero" aria-label="SignBridge AI Welcome">
    <canvas id="sbl-canvas" class="sbl-canvas" aria-hidden="true"></canvas>
    <div class="sbl-vignette" aria-hidden="true"></div>

    <div class="sbl-content">
      <nav class="sbl-nav" aria-label="Landing Navigation">
        <div class="sbl-logo">
          <span class="sbl-logo-mark">
            <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#8CD3CF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M4 15c2.2-5.5 6.4-8.5 11.5-8.5"/>
              <path d="M8.5 17.5c1.8-4 5-6.2 9.5-6.2"/>
              <circle cx="18" cy="11.3" r="1.8" fill="#C26D4F" stroke="none"/>
              <circle cx="5.2" cy="15.2" r="1.5" fill="#8CD3CF" stroke="none"/>
            </svg>
          </span>
          <span class="sbl-logo-text">SignBridge AI</span>
        </div>

        <div class="sbl-nav-actions">
          <button type="button" class="sbl-nav-btn" data-target="About">About</button>
          <button type="button" class="sbl-nav-btn sbl-nav-btn-solid" data-target="Home">Enter App</button>
        </div>
      </nav>

      <div class="sbl-center">
        <div class="sbl-kicker">
          <span class="sbl-kicker-line"></span>
          <span>Designed for silent, visual connection</span>
          <span class="sbl-kicker-line"></span>
        </div>

        <h1 class="sbl-headline">
          Where quiet hands<br />
          find a <em>shared voice</em>.
        </h1>

        <p class="sbl-sub">
          A calm, two-way space bridging Indian Sign Language users and everyday conversation —
          shaped through sight, movement, and warmth rather than noise.
        </p>

        <div class="sbl-cta-row">
          <button type="button" class="sbl-cta sbl-cta-pri" data-target="Home">
            <span>Open Workspace</span>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14"/><path d="m13 6 6 6-6 6"/></svg>
          </button>
          <button type="button" class="sbl-cta sbl-cta-sec" data-target="Sign to Speech">
            <span>Try Sign to Speech</span>
          </button>
        </div>

        <div class="sbl-hint">
          <span>Move your cursor or click anywhere to send a silent wave</span>
        </div>
      </div>

      <div class="sbl-bottom-strip">
        <div class="sbl-stat">
          <span class="sbl-stat-num">Two-Way</span>
          <span class="sbl-stat-lbl">Sign, text &amp; voice flow</span>
        </div>
        <div class="sbl-divider"></div>
        <div class="sbl-stat">
          <span class="sbl-stat-num">9 Signs</span>
          <span class="sbl-stat-lbl">Everyday ISL vocabulary</span>
        </div>
        <div class="sbl-divider"></div>
        <div class="sbl-stat">
          <span class="sbl-stat-num">Visual First</span>
          <span class="sbl-stat-lbl">Calm, accessible contrast</span>
        </div>
      </div>
    </div>
  </section>

  <section class="sbl-flow" aria-label="Communication pathways">
    <div class="sbl-flow-head">
      <div class="sbl-flow-eyebrow">How it connects</div>
      <h2 class="sbl-flow-title">Every conversation moves <em>both ways</em></h2>
    </div>

    <div class="sbl-cards">
      <button type="button" class="sbl-card" data-target="Sign to Speech">
        <span class="sbl-card-icon">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 11V6a2 2 0 0 0-4 0v5"/><path d="M14 10V4a2 2 0 0 0-4 0v6"/><path d="M10 10.5V6a2 2 0 0 0-4 0v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>
        </span>
        <span class="sbl-card-tag">Sign → Speech</span>
        <span class="sbl-card-title">Read hand signs aloud</span>
        <span class="sbl-card-desc">Record a short gesture with your camera or clip to see the matched word and hear it spoken.</span>
        <span class="sbl-card-link">Open Sign to Speech →</span>
      </button>

      <button type="button" class="sbl-card" data-target="Text to Sign">
        <span class="sbl-card-icon sbl-card-icon-clay">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7V5h16v2"/><path d="M12 5v14"/><path d="M9 19h6"/><path d="M16.5 14.5c1.5-.8 2.8-.2 3.5.8"/></svg>
        </span>
        <span class="sbl-card-tag sbl-card-tag-clay">Text → Sign</span>
        <span class="sbl-card-title">Type to show signs</span>
        <span class="sbl-card-desc">Turn everyday English words into clear, sequential Indian Sign Language video clips.</span>
        <span class="sbl-card-link">Open Text to Sign →</span>
      </button>

      <button type="button" class="sbl-card" data-target="Voice to Sign">
        <span class="sbl-card-icon">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 10a7 7 0 0 0 14 0"/><path d="M12 17v4"/><path d="M8 21h8"/></svg>
        </span>
        <span class="sbl-card-tag">Voice → Sign</span>
        <span class="sbl-card-title">Speak into visual sign</span>
        <span class="sbl-card-desc">Capture spoken words through your microphone and replay them immediately as sign clips.</span>
        <span class="sbl-card-link">Open Voice to Sign →</span>
      </button>
    </div>
  </section>

  <section class="sbl-palette-note" aria-label="Supported vocabulary preview">
    <div class="sbl-vocab-head">Supported vocabulary</div>
    <div class="sbl-vocab-list" id="sbl-vocab-list"></div>
    <div class="sbl-foot">
      Crafted in calm seafoam, deep turquoise, warm alabaster &amp; clay — a palette built around visual clarity and quiet dignity.
    </div>
  </section>
</div>
"""

LANDING_HERO_CSS = """
.sbl-page {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  color: #14212B;
  max-width: 1240px;
  margin: 0 auto;
  padding: 18px 0 24px 0;
}

.sbl-hero {
  position: relative;
  width: 100%;
  min-height: 620px;
  background: #FAF8F4;
  border: 1px solid #E6E1D8;
  border-radius: 28px;
  overflow: hidden;
  box-shadow: 0 24px 60px rgba(20, 33, 43, 0.06);
  display: flex;
  flex-direction: column;
  user-select: none;
  cursor: default;
}

.sbl-canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
}

.sbl-vignette {
  position: absolute;
  inset: 0;
  background:
    radial-gradient(circle at 50% 48%, rgba(250, 248, 244, 0.78) 0%, rgba(250, 248, 244, 0.25) 46%, rgba(250, 248, 244, 0.05) 100%);
  pointer-events: none;
}

.sbl-content {
  position: relative;
  z-index: 2;
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 24px 36px 26px 36px;
  pointer-events: none;
}

.sbl-nav {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}

.sbl-logo {
  display: flex;
  align-items: center;
  gap: 10px;
}

.sbl-logo-mark {
  width: 36px;
  height: 36px;
  border-radius: 11px;
  background: #13222B;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 6px 16px rgba(19, 34, 43, 0.16);
}

.sbl-logo-text {
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #14212B;
}

.sbl-nav-actions {
  display: flex;
  align-items: center;
  gap: 10px;
  pointer-events: auto;
}

.sbl-nav-btn {
  position: relative;
  overflow: hidden;
  border: 1px solid transparent;
  background: transparent;
  color: #4B5A65;
  font-family: inherit;
  font-size: 13px;
  font-weight: 600;
  padding: 8px 16px;
  border-radius: 999px;
  cursor: pointer;
  transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1),
              color 0.22s ease,
              background-color 0.22s ease,
              box-shadow 0.25s ease;
}

.sbl-nav-btn:hover {
  color: #14212B;
  background: rgba(20, 33, 43, 0.06);
  transform: translateY(-1px);
}

.sbl-nav-btn:active {
  transform: translateY(0) scale(0.97);
}

.sbl-nav-btn-solid {
  background: #13222B;
  color: #FFFFFF;
  box-shadow: 0 6px 16px rgba(19, 34, 43, 0.14);
}

.sbl-nav-btn-solid:hover {
  background: #0E6E73;
  color: #FFFFFF;
  transform: translateY(-2px);
  box-shadow: 0 10px 22px rgba(14, 110, 115, 0.26);
}

@keyframes sblSlideUp {
  from { opacity: 0; transform: translateY(18px); }
  to { opacity: 1; transform: translateY(0); }
}

.sbl-nav {
  animation: sblSlideUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.sbl-kicker {
  animation: sblSlideUp 0.6s cubic-bezier(0.22, 1, 0.36, 1) 0.06s both;
}

.sbl-headline {
  animation: sblSlideUp 0.65s cubic-bezier(0.22, 1, 0.36, 1) 0.14s both;
}

.sbl-sub {
  animation: sblSlideUp 0.65s cubic-bezier(0.22, 1, 0.36, 1) 0.22s both;
}

.sbl-cta-row {
  animation: sblSlideUp 0.65s cubic-bezier(0.22, 1, 0.36, 1) 0.3s both;
}

.sbl-hint {
  animation: sblSlideUp 0.65s cubic-bezier(0.22, 1, 0.36, 1) 0.36s both;
}

.sbl-bottom-strip {
  animation: sblSlideUp 0.7s cubic-bezier(0.22, 1, 0.36, 1) 0.42s both;
}

.sbl-center {
  max-width: 720px;
  margin: 0 auto;
  text-align: center;
  padding: 36px 0 28px 0;
}

.sbl-kicker {
  display: inline-flex;
  align-items: center;
  gap: 12px;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: #0E6E73;
  margin-bottom: 20px;
}

.sbl-kicker-line {
  width: 24px;
  height: 1px;
  background: rgba(14, 110, 115, 0.45);
}

.sbl-headline {
  font-family: 'Instrument Serif', Georgia, serif;
  font-size: clamp(46px, 6.2vw, 78px);
  font-weight: 400;
  line-height: 1.02;
  letter-spacing: -0.02em;
  color: #14212B;
  margin: 0;
}

.sbl-headline em {
  font-style: italic;
  color: #0E6E73;
}

.sbl-sub {
  margin: 22px auto 0 auto;
  max-width: 540px;
  font-size: 16px;
  line-height: 1.65;
  color: #4B5A65;
}

.sbl-cta-row {
  display: flex;
  align-items: center;
  justify-content: center;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 30px;
  pointer-events: auto;
}

.sbl-cta {
  position: relative;
  overflow: hidden;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-family: inherit;
  font-size: 14.5px;
  font-weight: 600;
  padding: 13px 26px;
  border-radius: 999px;
  cursor: pointer;
  transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1),
              background-color 0.25s ease,
              border-color 0.25s ease,
              color 0.25s ease,
              box-shadow 0.28s ease;
  border: 1px solid transparent;
}

.sbl-cta::before {
  content: "";
  position: absolute;
  top: 0;
  left: -120%;
  width: 60%;
  height: 100%;
  background: linear-gradient(120deg, transparent, rgba(255, 255, 255, 0.28), transparent);
  transform: skewX(-18deg);
  transition: left 0.65s cubic-bezier(0.22, 1, 0.36, 1);
  pointer-events: none;
}

.sbl-cta:hover::before {
  left: 140%;
}

.sbl-cta svg {
  transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1);
}

.sbl-cta:hover svg {
  transform: translateX(5px);
}

.sbl-cta:active {
  transform: translateY(0) scale(0.975) !important;
}

.sbl-cta-pri {
  background: #0E6E73;
  color: #FFFFFF;
  box-shadow: 0 10px 24px rgba(14, 110, 115, 0.24);
}

.sbl-cta-pri:hover {
  background: #0A565A;
  transform: translateY(-3px);
  box-shadow: 0 16px 32px rgba(14, 110, 115, 0.32);
}

.sbl-cta-sec {
  background: rgba(255, 255, 255, 0.88);
  color: #14212B;
  border-color: #D5CEC2;
  backdrop-filter: blur(8px);
}

.sbl-cta-sec:hover {
  border-color: #0E6E73;
  color: #0E6E73;
  background: #FFFFFF;
  transform: translateY(-3px);
  box-shadow: 0 12px 24px rgba(20, 33, 43, 0.08);
}

.sbl-cta:focus-visible,
.sbl-nav-btn:focus-visible,
.sbl-card:focus-visible {
  outline: 2px solid #0E6E73;
  outline-offset: 3px;
}

.sbl-hint {
  margin-top: 24px;
  display: inline-flex;
  align-items: center;
  font-size: 12.5px;
  color: #6C7982;
  letter-spacing: 0.01em;
}

.sbl-bottom-strip {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 28px;
  padding: 14px 22px;
  border-radius: 16px;
  background: rgba(255, 255, 255, 0.72);
  border: 1px solid rgba(230, 225, 216, 0.9);
  backdrop-filter: blur(10px);
  margin: 0 auto;
  flex-wrap: wrap;
}

.sbl-stat {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
}

.sbl-stat-num {
  font-size: 13.5px;
  font-weight: 700;
  color: #14212B;
  letter-spacing: -0.01em;
}

.sbl-stat-lbl {
  font-size: 11.5px;
  color: #6C7982;
  margin-top: 1px;
}

.sbl-divider {
  width: 1px;
  height: 26px;
  background: #DDD7CC;
}

/* Flow Cards Section */
.sbl-flow {
  padding: 46px 6px 26px 6px;
}

.sbl-flow-head {
  text-align: center;
  margin-bottom: 26px;
}

.sbl-flow-eyebrow {
  font-size: 11.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.11em;
  color: #C26D4F;
  margin-bottom: 8px;
}

.sbl-flow-title {
  font-family: 'Instrument Serif', Georgia, serif;
  font-size: clamp(30px, 3.6vw, 42px);
  font-weight: 400;
  color: #14212B;
  margin: 0;
  letter-spacing: -0.015em;
}

.sbl-flow-title em {
  font-style: italic;
  color: #0E6E73;
}

.sbl-cards {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 18px;
}

.sbl-card {
  position: relative;
  overflow: hidden;
  appearance: none;
  text-align: left;
  background: #FFFFFF;
  border: 1px solid #E6E1D8;
  border-radius: 20px;
  padding: 26px 24px;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  font-family: inherit;
  box-shadow: 0 4px 16px rgba(20, 33, 43, 0.035);
  transition: transform 0.34s cubic-bezier(0.22, 1, 0.36, 1),
              border-color 0.28s ease,
              box-shadow 0.34s cubic-bezier(0.22, 1, 0.36, 1);
  animation: sblSlideUp 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.sbl-card:nth-child(1) { animation-delay: 0.12s; }
.sbl-card:nth-child(2) { animation-delay: 0.22s; }
.sbl-card:nth-child(3) { animation-delay: 0.32s; }

.sbl-card::after {
  content: "";
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: 3px;
  background: linear-gradient(90deg, #0E6E73, #73B3B0);
  transform: scaleX(0);
  transform-origin: left center;
  transition: transform 0.4s cubic-bezier(0.22, 1, 0.36, 1);
}

.sbl-card:nth-child(2)::after {
  background: linear-gradient(90deg, #C26D4F, #E0A28A);
}

.sbl-card:hover {
  transform: translateY(-6px);
  border-color: rgba(14, 110, 115, 0.42);
  box-shadow: 0 22px 42px rgba(20, 33, 43, 0.09);
}

.sbl-card:hover::after {
  transform: scaleX(1);
}

.sbl-card:active {
  transform: translateY(-2px) scale(0.99);
}

.sbl-card-icon {
  width: 46px;
  height: 46px;
  border-radius: 13px;
  background: #E4F1F1;
  color: #0E6E73;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 18px;
  transition: transform 0.34s cubic-bezier(0.22, 1, 0.36, 1),
              background-color 0.28s ease,
              color 0.28s ease;
}

.sbl-card-icon-clay {
  background: #F7EAE4;
  color: #C26D4F;
}

.sbl-card:hover .sbl-card-icon {
  transform: translateY(-2px) scale(1.08) rotate(-2deg);
  background: #0E6E73;
  color: #FFFFFF;
}

.sbl-card:hover .sbl-card-icon-clay {
  background: #C26D4F;
  color: #FFFFFF;
}

.sbl-card-tag {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: #0E6E73;
  margin-bottom: 6px;
}

.sbl-card-tag-clay {
  color: #C26D4F;
}

.sbl-card-title {
  font-size: 18px;
  font-weight: 700;
  color: #14212B;
  letter-spacing: -0.015em;
  margin-bottom: 8px;
}

.sbl-card-desc {
  font-size: 13.5px;
  line-height: 1.58;
  color: #4B5A65;
  flex: 1;
}

.sbl-card-link {
  margin-top: 18px;
  font-size: 13px;
  font-weight: 600;
  color: #0E6E73;
  transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), color 0.22s ease;
}

.sbl-card:hover .sbl-card-link {
  transform: translateX(6px);
  color: #0A565A;
}

/* Vocabulary Strip */
.sbl-palette-note {
  margin-top: 10px;
  padding: 26px 28px;
  background: #F2EEE7;
  border: 1px solid #E6E1D8;
  border-radius: 20px;
  text-align: center;
}

.sbl-vocab-head {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.11em;
  color: #6C7982;
  margin-bottom: 14px;
}

.sbl-vocab-list {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
}

.sbl-vocab-item {
  display: inline-flex;
  align-items: center;
  background: #FFFFFF;
  border: 1px solid #E2DCD1;
  color: #14212B;
  font-size: 13px;
  font-weight: 500;
  padding: 7px 16px;
  border-radius: 999px;
  text-transform: capitalize;
  transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1),
              border-color 0.22s ease,
              background-color 0.22s ease,
              color 0.22s ease,
              box-shadow 0.26s ease;
}

.sbl-vocab-item:hover {
  border-color: #0E6E73;
  background: #E4F1F1;
  color: #0A565A;
  transform: translateY(-3px);
  box-shadow: 0 8px 18px rgba(14, 110, 115, 0.14);
}

.sbl-foot {
  margin-top: 18px;
  font-size: 12.5px;
  color: #6C7982;
}

@media (max-width: 860px) {
  .sbl-content {
    padding: 20px 20px 22px 20px;
  }
  .sbl-cards {
    grid-template-columns: 1fr;
  }
  .sbl-divider {
    display: none;
  }
  .sbl-bottom-strip {
    gap: 16px;
  }
}
</style>
"""

LANDING_HERO_JS = """
export default function(component) {
  const { setTriggerValue, parentElement, data } = component;
  const hero = parentElement.querySelector('#sbl-hero');
  const canvas = parentElement.querySelector('#sbl-canvas');
  const vocabWrap = parentElement.querySelector('#sbl-vocab-list');

  // Populate vocabulary chips cleanly
  if (vocabWrap && data && Array.isArray(data.words)) {
    vocabWrap.innerHTML = '';
    data.words.forEach((w) => {
      const span = document.createElement('span');
      span.className = 'sbl-vocab-item';
      span.textContent = w;
      vocabWrap.appendChild(span);
    });
  }

  // Bind navigation triggers
  const triggerButtons = parentElement.querySelectorAll('[data-target]');
  const cleanups = [];
  triggerButtons.forEach((btn) => {
    const handler = (e) => {
      e.stopPropagation();
      const target = btn.getAttribute('data-target');
      if (target) {
        setTriggerValue('action', { target, ts: Date.now() });
      }
    };
    btn.addEventListener('click', handler);
    cleanups.push(() => btn.removeEventListener('click', handler));
  });

  if (!hero || !canvas) {
    return () => cleanups.forEach((fn) => fn());
  }

  const ctx = canvas.getContext('2d');
  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Serene Deaf-culture / silent communication dot palette
  const C_REST = [202, 195, 183];     // Warm Stone
  const C_SEAFOAM = [115, 179, 176];  // Soft Seafoam
  const C_TEAL = [14, 110, 115];      // Deep Turquoise
  const C_CLAY = [194, 109, 79];      // Warm Terracotta Clay

  const lerp = (a, b, t) => a + (b - a) * t;
  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

  function sampleWaveColor(energy) {
    // energy in [0, 1]: stone -> seafoam -> turquoise -> clay crest
    const e = clamp(energy, 0, 1);
    let r, g, b;
    if (e < 0.35) {
      const t = e / 0.35;
      r = lerp(C_REST[0], C_SEAFOAM[0], t);
      g = lerp(C_REST[1], C_SEAFOAM[1], t);
      b = lerp(C_REST[2], C_SEAFOAM[2], t);
    } else if (e < 0.72) {
      const t = (e - 0.35) / 0.37;
      r = lerp(C_SEAFOAM[0], C_TEAL[0], t);
      g = lerp(C_SEAFOAM[1], C_TEAL[1], t);
      b = lerp(C_SEAFOAM[2], C_TEAL[2], t);
    } else {
      const t = (e - 0.72) / 0.28;
      r = lerp(C_TEAL[0], C_CLAY[0], t);
      g = lerp(C_TEAL[1], C_CLAY[1], t);
      b = lerp(C_TEAL[2], C_CLAY[2], t);
    }
    return `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)})`;
  }

  let width = 0;
  let height = 0;
  let dpr = 1;
  let dots = [];
  let spacing = 30;

  const pointer = { x: -9999, y: -9999, active: false, vx: 0, vy: 0, lastX: 0, lastY: 0 };
  const ripples = [];

  function buildGrid() {
    const rect = hero.getBoundingClientRect();
    width = Math.max(300, Math.floor(rect.width));
    height = Math.max(420, Math.floor(rect.height));
    dpr = Math.min(window.devicePixelRatio || 1, 2);

    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    spacing = width < 640 ? 26 : 30;
    const cols = Math.ceil(width / spacing) + 1;
    const rows = Math.ceil(height / spacing) + 1;
    const offsetX = (width - (cols - 1) * spacing) / 2;
    const offsetY = (height - (rows - 1) * spacing) / 2;

    dots = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        dots.push({
          bx: offsetX + c * spacing,
          by: offsetY + r * spacing,
          energy: 0,
        });
      }
    }
  }

  function addRipple(x, y, maxR) {
    ripples.push({
      x,
      y,
      radius: 0,
      maxRadius: maxR || Math.hypot(width, height) * 0.58,
      strength: 1,
    });
    if (ripples.length > 5) ripples.shift();
  }

  const onPointerMove = (e) => {
    const rect = hero.getBoundingClientRect();
    const nx = e.clientX - rect.left;
    const ny = e.clientY - rect.top;
    if (pointer.active) {
      pointer.vx = nx - pointer.lastX;
      pointer.vy = ny - pointer.lastY;
    }
    pointer.lastX = nx;
    pointer.lastY = ny;
    pointer.x = nx;
    pointer.y = ny;
    pointer.active = true;
  };

  const onPointerLeave = () => {
    pointer.active = false;
  };

  const onClick = (e) => {
    const rect = hero.getBoundingClientRect();
    addRipple(e.clientX - rect.left, e.clientY - rect.top);
  };

  const onTouchMove = (e) => {
    if (!e.touches || !e.touches[0]) return;
    const rect = hero.getBoundingClientRect();
    pointer.x = e.touches[0].clientX - rect.left;
    pointer.y = e.touches[0].clientY - rect.top;
    pointer.active = true;
  };

  hero.addEventListener('pointermove', onPointerMove);
  hero.addEventListener('pointerleave', onPointerLeave);
  hero.addEventListener('click', onClick);
  hero.addEventListener('touchmove', onTouchMove, { passive: true });
  hero.addEventListener('touchend', onPointerLeave);

  buildGrid();
  if (!reducedMotion) {
    // One calm welcome ripple radiating from center on load
    addRipple(width * 0.5, height * 0.46, Math.max(width, height) * 0.65);
  }

  let resizeObserver = null;
  if (typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(() => buildGrid());
    resizeObserver.observe(hero);
  } else {
    window.addEventListener('resize', buildGrid);
  }

  let rafId = null;
  let time = 0;

  function renderFrame() {
    time += reducedMotion ? 0 : 0.018;
    ctx.clearRect(0, 0, width, height);

    // Update expanding ripples
    for (let i = ripples.length - 1; i >= 0; i--) {
      const rp = ripples[i];
      rp.radius += 5.2;
      rp.strength = 1 - rp.radius / rp.maxRadius;
      if (rp.radius >= rp.maxRadius) {
        ripples.splice(i, 1);
      }
    }

    const mouseRadius = width < 640 ? 125 : 195;
    const bandWidth = 72;

    for (let i = 0; i < dots.length; i++) {
      const d = dots[i];

      // Gentle ambient diagonal wave
      const ambientWave = reducedMotion
        ? 0.2
        : 0.5 + 0.5 * Math.sin(time * 1.15 + d.bx * 0.0085 + d.by * 0.0065);
      const ambientEnergy = ambientWave * 0.14;

      // Mouse wave energy with smooth cosine falloff
      let targetEnergy = ambientEnergy;
      let liftY = reducedMotion ? 0 : (ambientWave - 0.5) * 2.2;
      let pushX = 0;

      if (pointer.active) {
        const dx = d.bx - pointer.x;
        const dy = d.by - pointer.y;
        const dist = Math.hypot(dx, dy);
        if (dist < mouseRadius) {
          const norm = dist / mouseRadius;
          const falloff = Math.pow(Math.cos(norm * Math.PI * 0.5), 2);
          const waveCrest = 0.55 + 0.45 * Math.sin(norm * 6.5 - time * 5.0);
          const influence = falloff * (0.65 + 0.35 * waveCrest);
          if (influence > targetEnergy) targetEnergy = influence;

          if (!reducedMotion && dist > 0.01) {
            liftY -= falloff * 5.5;
            pushX += (dx / dist) * falloff * 3.0;
          }
        }
      }

      // Concentric click ripple contribution
      for (let r = 0; r < ripples.length; r++) {
        const rp = ripples[r];
        const dx = d.bx - rp.x;
        const dy = d.by - rp.y;
        const dist = Math.hypot(dx, dy);
        const delta = Math.abs(dist - rp.radius);
        if (delta < bandWidth) {
          const band = Math.pow(Math.cos((delta / bandWidth) * Math.PI * 0.5), 2);
          const rEnergy = band * rp.strength * 0.92;
          if (rEnergy > targetEnergy) targetEnergy = rEnergy;
          if (!reducedMotion) {
            liftY -= band * rp.strength * 6.0;
          }
        }
      }

      // Silky trailing decay
      if (targetEnergy > d.energy) {
        d.energy = lerp(d.energy, targetEnergy, 0.38);
      } else {
        d.energy = lerp(d.energy, targetEnergy, 0.055);
      }

      const radius = 1.45 + d.energy * 2.85 + ambientWave * 0.45;
      const alpha = clamp(0.32 + d.energy * 0.65, 0.25, 0.96);

      ctx.globalAlpha = alpha;
      ctx.fillStyle = sampleWaveColor(d.energy);
      ctx.beginPath();
      ctx.arc(d.bx + pushX, d.by + liftY, radius, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.globalAlpha = 1;
    rafId = window.requestAnimationFrame(renderFrame);
  }

  renderFrame();

  return () => {
    if (rafId !== null) window.cancelAnimationFrame(rafId);
    hero.removeEventListener('pointermove', onPointerMove);
    hero.removeEventListener('pointerleave', onPointerLeave);
    hero.removeEventListener('click', onClick);
    hero.removeEventListener('touchmove', onTouchMove);
    hero.removeEventListener('touchend', onPointerLeave);
    if (resizeObserver) {
      resizeObserver.disconnect();
    } else {
      window.removeEventListener('resize', buildGrid);
    }
    cleanups.forEach((fn) => fn());
  };
}
"""

_landing_hero_component = st.components.v2.component(
    "signbridge_landing_hero",
    html=LANDING_HERO_HTML,
    css=LANDING_HERO_CSS,
    js=LANDING_HERO_JS,
)


def _is_mock_runtime() -> bool:
    """Return True when running inside a mocked Streamlit Runtime such as AppTest."""
    try:
        from unittest.mock import Base as MockBase
        from streamlit.runtime import Runtime

        return Runtime.exists() and isinstance(Runtime.instance(), MockBase)
    except Exception:
        return False


def _init_session_state() -> None:
    defaults = {
        "nav_page": "Landing",
        "last_landing_action_ts": None,
        "last_prediction": None,
        "last_recognized_raw": None,
        "tts_audio_bytes": None,
        "browser_preview_rgb": None,
        "last_browser_payload_sig": None,
        "recognition_status": "Ready.",
        "voice_transcript": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _stitch_videos_to_mp4(video_paths: List[Path]) -> Optional[bytes]:
    """Concatenate multiple verified MP4 clips into a single sequential MP4."""
    if not video_paths:
        return None
    if len(video_paths) == 1:
        return video_paths[0].read_bytes()

    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

    with tempfile.TemporaryDirectory(prefix="signbridge_seq_") as tmpdir:
        tmp_dir = Path(tmpdir)
        list_file = tmp_dir / "concat.txt"
        out_file = tmp_dir / "sequence.mp4"

        lines = [
            f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for p in video_paths
        ]
        list_file.write_text("\n".join(lines), encoding="utf-8")

        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_file),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-an",
            "-movflags", "+faststart",
            str(out_file),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and out_file.is_file() and out_file.stat().st_size > 0:
            return out_file.read_bytes()
    return None


def _render_page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    eyebrow_html = f"<div class='page-eyebrow'>{eyebrow}</div>" if eyebrow else ""
    subtitle_html = f"<p class='page-subtitle'>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"""
        <div class='page-header'>
            {eyebrow_html}
            <h2 class='page-title'>{title}</h2>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_vocab_chips(words: List[str]) -> None:
    chips = "".join(f"<span class='vocab-chip'>{w}</span>" for w in words)
    st.markdown(f"<div class='vocab-wrap'>{chips}</div>", unsafe_allow_html=True)


def _render_prediction_panel(
    prediction: Optional[SignPrediction],
    status_text: str,
    auto_play_audio: bool = False,
    show_controls: bool = True,
    render_audio: bool = True,
) -> None:
    st.markdown(
        f"<div class='status-line'><strong>Status:</strong> {status_text}</div>",
        unsafe_allow_html=True,
    )

    if prediction is None:
        lower_status = status_text.lower()
        if "both hands" in lower_status:
            empty_title = "Both Hands Needed"
            empty_desc = "Step back slightly so both hands remain inside the frame guide."
        elif "no hands" in lower_status:
            empty_title = "No Hands Visible"
            empty_desc = "Move into even lighting and keep your hands clearly in view."
        else:
            empty_title = "Ready to Recognize"
            empty_desc = "Enable the camera and capture a 2-second sign to translate it to speech."
        st.markdown(
            f"""
            <div class='clean-card'>
                <div class='clean-card-icon'>{ICON_HAND}</div>
                <div class='clean-card-label'>Output</div>
                <h3>{empty_title}</h3>
                <p>{empty_desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    panel_cls = "result-panel" if prediction.is_confident else "result-panel result-panel-warn"
    caption = "Recognized Sign" if prediction.is_confident else "Low Confidence"
    st.markdown(
        f"""
        <div class='{panel_cls}'>
            <div class='result-caption'>{caption}</div>
            <div class='result-word'>{prediction.display_label}</div>
            <div class='result-meta'>
                Confidence: <strong>{prediction.confidence_percent:.1f}%</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(min(max(prediction.confidence, 0.0), 1.0))

    if show_controls:
        if st.button("Speak Word", key="manual_speak_btn", width="stretch"):
            try:
                st.session_state.tts_audio_bytes = synthesize_speech_wav(
                    prediction.display_label
                )
                auto_play_audio = True
            except Exception as exc:
                st.error(f"Text-to-speech failed: {exc}")

    if render_audio and st.session_state.tts_audio_bytes:
        st.audio(
            st.session_state.tts_audio_bytes,
            format="audio/wav",
            autoplay=auto_play_audio,
        )

    if show_controls:
        with st.expander("All Sign Scores"):
            prob_df = pd.DataFrame(
                [
                    {"Sign": k.split(". ", 1)[-1], "Confidence (%)": round(v * 100, 2)}
                    for k, v in sorted(
                        prediction.all_probabilities.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                ]
            )
            st.dataframe(prob_df, width="stretch", hide_index=True)


def _render_sign_sequence_output(text: str) -> None:
    """Shared clean renderer for Text-to-Sign and Voice-to-Sign output."""
    if not text or not text.strip():
        return

    try:
        result = translate_text_to_signs(text)
    except Exception as exc:
        st.error(f"Could not load ISL vocabulary: {exc}")
        return

    if result.unsupported_words:
        unsupported_str = ", ".join(result.unsupported_words)
        st.warning(
            f"Unsupported word(s): {unsupported_str}. Only verified ISL signs are displayed."
        )

    if result.missing_video_files:
        st.error(
            "Missing sign video files: "
            + ", ".join(result.missing_video_files)
        )

    if not result.matched_signs:
        st.info(
            "No matching signs found. Supported words: loud, happy, long, short, "
            "big, large, small, little, hot, good, dry."
        )
        return

    if len(result.matched_signs) > 1:
        st.markdown("<div class='section-heading'>Sequential Sign Playback</div>", unsafe_allow_html=True)
        seq_paths = [entry.video_path for _, entry in result.matched_signs]
        stitched_bytes = _stitch_videos_to_mp4(seq_paths)
        if stitched_bytes:
            _, center_vid, _ = st.columns([0.15, 0.7, 0.15])
            with center_vid:
                st.video(stitched_bytes)

    st.markdown("<div class='section-heading'>Matched Sign Videos</div>", unsafe_allow_html=True)
    cols = st.columns(min(3, len(result.matched_signs)))
    for idx, (phrase, entry) in enumerate(result.matched_signs):
        col = cols[idx % len(cols)]
        with col:
            st.markdown(
                f"<div class='video-label-bar'>{idx + 1}. {phrase}</div>",
                unsafe_allow_html=True,
            )
            st.video(str(entry.video_path))


def page_landing(predictor: SignPredictor) -> None:
    """Serene interactive landing page with dot-wave ripple animation."""
    st.markdown(LANDING_PAGE_CSS, unsafe_allow_html=True)

    words = predictor.supported_display_labels
    if not _is_mock_runtime():
        res = _landing_hero_component(
            key="signbridge_landing",
            data={"words": words},
            on_action_change=lambda: None,
        )
        action = getattr(res, "action", None)
        if isinstance(action, dict):
            ts = action.get("ts")
            target = action.get("target")
            valid_targets = set(PAGES)
            if target in valid_targets and ts != st.session_state.get("last_landing_action_ts"):
                st.session_state["last_landing_action_ts"] = ts
                st.session_state.nav_page = target
                st.rerun()
        return

    # Graceful fallback for mocked AppTest runtime
    st.markdown(
        """
        <div class='home-banner'>
            <div class='home-banner-inner'>
                <h1>Where quiet hands find a <em>shared voice</em>.</h1>
                <p>A calm, two-way communication space built for sight, expression, and clarity.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Workspace", key="landing_fallback_enter", type="primary"):
        st.session_state.nav_page = "Home"
        st.rerun()


def page_home(predictor: SignPredictor) -> None:
    st.markdown(
        """
        <div class='home-banner'>
            <div class='home-banner-inner'>
                <h1>Choose how you'd like to <em>connect</em></h1>
                <p>
                    Read hand signs into spoken words, or turn typed and spoken phrases into
                    clear Indian Sign Language video clips.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            f"""
            <div class='clean-card'>
                <div class='clean-card-icon'>{ICON_HAND}</div>
                <div class='clean-card-label'>Sign → Speech</div>
                <h3>Sign to Speech</h3>
                <p>Capture a sign with your camera or video clip and hear the recognized word aloud.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Sign to Speech", key="home_s2s", type="primary", width="stretch"):
            st.session_state.nav_page = "Sign to Speech"
            st.rerun()

    with c2:
        st.markdown(
            f"""
            <div class='clean-card clay-accent'>
                <div class='clean-card-icon clay'>{ICON_TEXT}</div>
                <div class='clean-card-label clay'>Text → Sign</div>
                <h3>Text to Sign</h3>
                <p>Type everyday English words to play matching Indian Sign Language clips in sequence.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Text to Sign", key="home_t2s", width="stretch"):
            st.session_state.nav_page = "Text to Sign"
            st.rerun()

    with c3:
        st.markdown(
            f"""
            <div class='clean-card'>
                <div class='clean-card-icon'>{ICON_MIC}</div>
                <div class='clean-card-label'>Voice → Sign</div>
                <h3>Voice to Sign</h3>
                <p>Speak naturally into your microphone and replay the message visually as sign videos.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Voice to Sign", key="home_v2s", width="stretch"):
            st.session_state.nav_page = "Voice to Sign"
            st.rerun()

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-heading'>Supported Signs</div>", unsafe_allow_html=True)
    _render_vocab_chips(predictor.supported_display_labels)


def _run_video_prediction_ui(
    video_path: Path,
    source_label: str,
    predictor: SignPredictor,
    detector,
    confidence_threshold: float,
    auto_speak: bool,
) -> None:
    """Run 30-frame dual-view MediaPipe extraction + CNN prediction on a video file."""
    with st.spinner("Analyzing sign video..."):
        features, hand_mask = extract_video_features(video_path, detector)
        detected_frames = int(hand_mask.any(axis=1).sum())
        if detected_frames == 0:
            st.warning("No hands detected in the selected video.")
            return

        pred = predictor.predict(features, confidence_threshold=confidence_threshold)
        st.session_state.last_prediction = pred
        st.session_state.last_recognized_raw = pred.raw_label
        st.session_state.recognition_status = f"{source_label} analyzed."
        if auto_speak and pred.is_confident:
            try:
                st.session_state.tts_audio_bytes = synthesize_speech_wav(
                    pred.display_label
                )
            except Exception:
                pass
        st.rerun()


def _process_browser_captured_frames(
    encoded_frames: List[str],
    predictor: SignPredictor,
    detector,
    confidence_threshold: float,
    min_hand_frames: int,
    require_both_hands: bool,
    auto_speak: bool,
) -> Optional[np.ndarray]:
    """Decode 30 browser JPEG frames, extract 136-D MediaPipe features, and predict."""
    if not encoded_frames or len(encoded_frames) < NUM_FRAMES:
        return None

    feats: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    preview_bgr: Optional[np.ndarray] = None
    best_hand_score = -1
    mid_idx = len(encoded_frames[:NUM_FRAMES]) // 2

    for idx, data_url in enumerate(encoded_frames[:NUM_FRAMES]):
        b64_part = data_url.split(",", 1)[-1] if "," in data_url else data_url
        raw = base64.b64decode(b64_part)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            feats.append(np.zeros(NUM_FEATURES, dtype=np.float32))
            masks.append(np.zeros(2, dtype=np.uint8))
            continue

        f_vec, h_mask, _ = extract_frame_features(frame, detector)
        feats.append(f_vec)
        masks.append(h_mask)
        score = int(h_mask.sum()) * 100 - abs(idx - mid_idx)
        if score > best_hand_score:
            best_hand_score = score
            preview_bgr = cv2.flip(draw_landmarks_from_features(frame, f_vec, draw_crop_guide=True), 1)

    mask_arr = np.asarray(masks, dtype=np.uint8)
    frames_with_hands = int(mask_arr.any(axis=1).sum())
    left_frames = int(mask_arr[:, 0].sum())
    right_frames = int(mask_arr[:, 1].sum())

    if frames_with_hands < min_hand_frames:
        st.session_state.last_prediction = None
        st.session_state.tts_audio_bytes = None
        st.session_state.recognition_status = (
            f"No hands detected ({frames_with_hands}/{NUM_FRAMES} active frames). "
            "Move into brighter light and keep your hands inside the box."
        )
        return preview_bgr

    if require_both_hands and (left_frames < 4 or right_frames < 4):
        st.session_state.last_prediction = None
        st.session_state.tts_audio_bytes = None
        st.session_state.recognition_status = (
            f"Both hands needed (detected left in {left_frames}/30, right in {right_frames}/30 frames). "
            "Step back so both hands fit in view, or uncheck 'Require both hands in frame'."
        )
        return preview_bgr

    tensor = build_sequence_tensor(feats)
    pred = predictor.predict(tensor, confidence_threshold=confidence_threshold)
    st.session_state.last_prediction = pred
    st.session_state.last_recognized_raw = pred.raw_label
    st.session_state.recognition_status = "Recognized from browser camera."
    if auto_speak and pred.is_confident:
        try:
            st.session_state.tts_audio_bytes = synthesize_speech_wav(pred.display_label)
        except Exception:
            pass
    return preview_bgr


def page_sign_to_speech(predictor: SignPredictor, detector) -> None:
    _render_page_header(
        "Sign to Speech",
        subtitle="Record a short sign or test with a video clip to see and hear the recognized word.",
        eyebrow="Direction 1 · Sign → Speech",
    )

    with st.sidebar:
        st.markdown("---")
        st.caption("Camera & Detection")
        confidence_threshold = st.slider("Confidence Level", min_value=0.20, max_value=0.95, value=0.40, step=0.05)
        min_hand_frames = st.slider("Hand Visibility", min_value=3, max_value=25, value=5, step=1)
        auto_speak = st.checkbox("Auto-speak output", value=True)
        require_both_hands = st.checkbox("Require both hands in frame", value=False)
        mirror_input = st.checkbox("Mirror camera", value=False)
        show_crop_guide = st.checkbox("Show frame guide", value=True)

    cam_col, res_col = st.columns([1.45, 1.0], gap="large")
    with cam_col:
        st.markdown("<div class='section-heading'>Camera Feed</div>", unsafe_allow_html=True)
        cam_res = None
        if not _is_mock_runtime():
            cam_res = _browser_cam_component(
                key="signbridge_bcam",
                data={"mirror": mirror_input, "show_guide": show_crop_guide},
                on_frames_change=lambda: None,
            )
        captured_frames = getattr(cam_res, "frames", None)
        browser_audio_autoplay = False
        if captured_frames:
            digest = hashlib.sha256()
            digest.update(str(len(captured_frames)).encode("utf-8"))
            digest.update(str(captured_frames[0]).encode("utf-8"))
            digest.update(str(captured_frames[-1]).encode("utf-8"))
            sig = digest.hexdigest()
            if sig != st.session_state.get("last_browser_payload_sig"):
                st.session_state["last_browser_payload_sig"] = sig
                with st.spinner("Analyzing hand movements..."):
                    preview_bgr = _process_browser_captured_frames(
                        captured_frames,
                        predictor,
                        detector,
                        confidence_threshold,
                        min_hand_frames,
                        require_both_hands,
                        auto_speak,
                    )
                if preview_bgr is not None:
                    st.session_state["browser_preview_rgb"] = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
                browser_audio_autoplay = bool(auto_speak and st.session_state.get("tts_audio_bytes"))

        if st.session_state.get("browser_preview_rgb") is not None:
            st.image(
                st.session_state["browser_preview_rgb"],
                caption="Captured Sign (Hand Tracking)",
                width="stretch",
            )

    with res_col:
        st.markdown("<div class='section-heading'>Recognized Output</div>", unsafe_allow_html=True)
        _render_prediction_panel(
            st.session_state.last_prediction,
            st.session_state.recognition_status,
            auto_play_audio=browser_audio_autoplay,
            show_controls=True,
            render_audio=True,
        )

    with st.expander("Test with Uploaded or Sample ISL Video", expanded=False):
        up_tab, sample_tab = st.tabs(["Upload Video", "Sample ISL Clips"])
        with up_tab:
            uploaded_vid = st.file_uploader(
                "Upload an ISL sign video",
                type=["mp4", "mov", "avi"],
                key="s2s_upload_vid",
            )
            if uploaded_vid is not None and st.button(
                "Run Uploaded Video", key="run_uploaded_video_btn", type="primary"
            ):
                suffix = Path(uploaded_vid.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_vid:
                    tmp_vid.write(uploaded_vid.read())
                    tmp_vid_path = Path(tmp_vid.name)
                try:
                    _run_video_prediction_ui(
                        tmp_vid_path,
                        "Uploaded video",
                        predictor,
                        detector,
                        confidence_threshold,
                        auto_speak,
                    )
                finally:
                    tmp_vid_path.unlink(missing_ok=True)

        with sample_tab:
            raw_videos = sorted((DATASET_DIR / "raw" / "videos").rglob("*.MOV"))
            if raw_videos:
                raw_root = DATASET_DIR / "raw" / "videos"
                choices = {str(p.relative_to(raw_root)): p for p in raw_videos}
            else:
                sample_mp4s = sorted(SIGN_VIDEOS_DIR.glob("*.mp4"))
                choices = {p.name: p for p in sample_mp4s}

            if choices:
                selected_key = st.selectbox("Select video", list(choices.keys()))
                if st.button("Run Prediction", key="run_sample_video_btn", type="primary"):
                    _run_video_prediction_ui(
                        choices[selected_key],
                        "Tested video",
                        predictor,
                        detector,
                        confidence_threshold,
                        auto_speak,
                    )
            else:
                st.caption("No sample ISL videos found.")


def page_text_to_sign() -> None:
    _render_page_header(
        "Text to Sign",
        subtitle="Type everyday English words to watch the matching Indian Sign Language sequence.",
        eyebrow="Direction 2 · Text → Sign",
    )

    try:
        _, entries = load_sign_vocabulary()
        supported_words = [e.canonical_sign for e in entries]
    except Exception as exc:
        st.error(f"Could not load vocabulary: {exc}")
        supported_words = []

    with st.container(border=True):
        examples = ["good happy", "hot dry", "big small", "loud short long"]
        ex_cols = st.columns(len(examples))
        for i, ex in enumerate(examples):
            if ex_cols[i].button(ex, key=f"ex_btn_{i}", width="stretch"):
                st.session_state["text_to_sign_input"] = ex

        user_text = st.text_input(
            "Enter English text",
            key="text_to_sign_input",
            placeholder="Type English words (e.g., good happy hot)...",
        )

    if supported_words:
        with st.expander("Supported Vocabulary"):
            _render_vocab_chips(supported_words)

    _render_sign_sequence_output(user_text)


def page_voice_to_sign() -> None:
    _render_page_header(
        "Voice to Sign",
        subtitle="Record spoken words and play them back visually as Indian Sign Language videos.",
        eyebrow="Direction 2 · Voice → Sign",
    )

    with st.container(border=True):
        tab_browser, tab_mic = st.tabs(["Browser Microphone", "Laptop Microphone"])

        with tab_browser:
            audio_input = st.audio_input("Record speech")
            if audio_input is not None:
                if st.button("Transcribe Audio", type="primary", key="transcribe_browser_btn", width="stretch"):
                    with st.spinner("Transcribing..."):
                        res = transcribe_audio_bytes(audio_input.getvalue())
                    if res.success:
                        st.session_state.voice_transcript = res.text
                        st.success(f"Detected speech: {res.text}")
                    else:
                        st.warning(res.error_message or "Speech recognition failed.")

        with tab_mic:
            mics = list_input_microphones()
            st.caption(
                f"{len(mics)} input device(s) available."
                if mics
                else "No input microphones detected."
            )
            duration = st.slider("Duration (seconds)", min_value=2, max_value=8, value=4)
            if st.button("Record Speech", key="record_sys_mic_btn", width="stretch"):
                with st.spinner(f"Listening for {duration} seconds..."):
                    res = record_and_transcribe_microphone(duration_seconds=float(duration))
                if res.success:
                    st.session_state.voice_transcript = res.text
                    st.success(f"Detected speech: {res.text}")
                else:
                    st.warning(res.error_message or "Microphone recognition failed.")

    _render_sign_sequence_output(st.session_state.voice_transcript)


def page_about(predictor: SignPredictor) -> None:
    _render_page_header(
        "About SignBridge AI",
        subtitle="Built around clarity, warmth, and visual dignity for two-way silent communication.",
        eyebrow="Our Purpose",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            f"""
            <div class='clean-card'>
                <div class='clean-card-icon'>{ICON_HAND}</div>
                <div class='clean-card-label'>Purpose</div>
                <h3>Two-Way Sign Communication</h3>
                <p>
                    Helps bridge everyday conversations between Indian Sign Language users and
                    non-signers through calm visual recognition and clear sign video playback.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class='clean-card'>
                <div class='clean-card-icon clay'>{ICON_TEXT}</div>
                <div class='clean-card-label clay'>Capabilities</div>
                <h3>Included Pathways</h3>
                <p>
                    Sign to Speech via browser camera or video clip, Text to Sign playback,
                    and Voice to Sign playback — all inside one quiet workspace.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-heading'>Supported Signs</div>", unsafe_allow_html=True)
    _render_vocab_chips(predictor.supported_display_labels)

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Helpful Notes**")
        st.markdown(
            "- This release supports 9 common Indian Sign Language words.\n"
            "- Keep both hands clearly inside the camera frame for best sign recognition.\n"
            "- Text and Voice to Sign play matching sign clips sequentially word by word.\n"
            "- Manual typing is always available if voice recording cannot be used."
        )


def main() -> None:
    _init_session_state()

    try:
        predictor = get_predictor()
        detector = get_hand_landmarker()
    except Exception as exc:
        st.error(f"Startup asset initialization failed: {exc}")
        st.stop()

    if st.session_state.nav_page == "Landing":
        page_landing(predictor)
        return

    with st.sidebar:
        st.markdown(
            f"""
            <div class='sb-brand'>
                <div class='sb-brand-mark'>{ICON_BRAND}</div>
                <div>
                    <div class='sb-brand-title'>SignBridge AI</div>
                    <div class='sb-brand-sub'>Visual ISL Platform</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for page_name in PAGES:
            is_active = st.session_state.nav_page == page_name
            if st.button(
                page_name,
                key=f"nav_btn_{page_name}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                if not is_active:
                    st.session_state.nav_page = page_name
                    st.rerun()

        st.markdown("---")
        if st.button("← Welcome Page", key="nav_btn_landing", type="secondary", width="stretch"):
            st.session_state.nav_page = "Landing"
            st.rerun()

        st.markdown(
            f"""
            <div class='sb-sidebar-foot'>
                <span>{len(predictor.supported_display_labels)} ISL signs ready</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.nav_page == "Home":
        page_home(predictor)
    elif st.session_state.nav_page == "Sign to Speech":
        page_sign_to_speech(predictor, detector)
    elif st.session_state.nav_page == "Text to Sign":
        page_text_to_sign()
    elif st.session_state.nav_page == "Voice to Sign":
        page_voice_to_sign()
    elif st.session_state.nav_page == "About":
        page_about(predictor)


if __name__ == "__main__":
    main()
