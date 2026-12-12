"""Execute the full solution and save the outputs in the notebook."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

if __name__ == "__main__":
    path = Path(__file__).with_name("solution.ipynb").resolve()
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook, kernel_name="python3", timeout=7200,
        resources={"metadata": {"path": str(path.parents[1])}},
    )
    client.execute()
    nbformat.write(notebook, path)

