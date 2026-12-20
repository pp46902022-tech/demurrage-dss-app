"""Entry point kept for deployments that point at the repository root.
The application itself lives in app/streamlit_app.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parent / "app" / "streamlit_app.py"), run_name="__main__")
