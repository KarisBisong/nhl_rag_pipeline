"""Environment loading.

R2 and ClickHouse credentials are owned by the warehouse repo, so they are
read from its .env instead of being copied here. This repo's own .env only
needs the vector store settings (PG_*), and any value set here wins.

The warehouse repo is expected next to this one (Desktop/Github/); set
WAREHOUSE_REPO_DIR to point somewhere else.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Root of this repo (the folder that contains nhl_rag/).
_REPO = Path(__file__).resolve().parents[1]

load_dotenv(_REPO / ".env")  # this repo first: its values take priority
_warehouse = Path(os.environ.get("WAREHOUSE_REPO_DIR", _REPO.parent / "nhldata_integrations_datawarehouse"))
load_dotenv(_warehouse / ".env", override=False)  # R2_*, CH_USER, CH_PASSWORD
