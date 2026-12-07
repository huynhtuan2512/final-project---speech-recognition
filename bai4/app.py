"""Offline Streamlit entry point for SpeechLab BT4."""
from pathlib import Path

from speechlab.ui.studio import main

main(Path(__file__).resolve().parent)
