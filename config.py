"""Paths can be configured without editing source files."""
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = os.environ.get('DLVP_DATA_ROOT', str(PROJECT_ROOT / 'data'))
