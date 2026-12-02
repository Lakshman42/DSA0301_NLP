"""
CorrectRAG Application Launcher.
Starts the FastAPI server with live reload and prints local access details.
"""

import sys
import os
from pathlib import Path
import uvicorn

# Ensure NLP folder is in Python system path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))


def main():
    print("=" * 70)
    print("   CorrectRAG: Self-Reflective RAG Pipeline with Haystack DAGs")
    print("=" * 70)
    print(" • Application Directory :", BASE_DIR)
    print(" • Access Web Dashboard : http://127.0.0.1:8000")
    print(" • Interactive API Docs : http://127.0.0.1:8000/docs")
    print("=" * 70)
    print(" Starting Uvicorn Web Server...\n")

    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )


if __name__ == "__main__":
    main()
