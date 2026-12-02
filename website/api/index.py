import sys
from pathlib import Path

# Add NLP project root to sys.path so `app.*` imports resolve on Vercel
nlp_dir = Path(__file__).resolve().parent.parent
if str(nlp_dir) not in sys.path:
    sys.path.insert(0, str(nlp_dir))

from app.main import app
