from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
notebooks = sorted((root / "src/preprocessing/sp500").glob("*.ipynb"))
if len(notebooks) != 8:
    raise RuntimeError("Expected eight S&P 500 preprocessing notebooks")
for path in notebooks:
    print("Executing", path.name, flush=True)
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, kernel_name="python3", timeout=900).execute(cwd=str(root))
