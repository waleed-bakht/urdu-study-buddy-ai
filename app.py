"""Streamlit entry point: streamlit run app.py"""
from pathlib import Path
import runpy

# Execute the UI script on every Streamlit rerun. Importing the module caches it,
# so its top-level Streamlit calls would otherwise run only on the first render.
runpy.run_path(str(Path(__file__).resolve().parent / "study_buddy" / "app.py"))

