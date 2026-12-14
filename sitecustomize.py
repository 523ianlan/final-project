"""Make workspace-only document dependencies available without changing Conda."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / '.deps'))
