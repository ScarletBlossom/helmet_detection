from __future__ import annotations

import sys
from pathlib import Path

import uvicorn

if __name__ == "__main__":
    # Add the parent directory to sys.path to import server module
    sys.path.insert(0, str(Path(__file__).parent.parent))
    uvicorn.run("server.api:app", host="0.0.0.0", port=8000, reload=False)
