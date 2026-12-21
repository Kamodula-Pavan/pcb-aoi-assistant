import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# never touch the real demo log, and never reach a real model server
os.environ.setdefault("COPILOT_DB", str(Path(tempfile.mkdtemp()) / "test.sqlite"))
os.environ.setdefault("COPILOT_BASE_URL", "http://127.0.0.1:9")
