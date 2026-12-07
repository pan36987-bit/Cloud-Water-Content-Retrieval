"""Execute Retrieval.ipynb with the active Python environment."""

import argparse
import sys
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="notebooks/Retrieval.ipynb")
    p.add_argument("--output", default="notebooks/Retrieval.ipynb")
    a = p.parse_args()
    src = Path(a.input).resolve()
    nb = nbformat.read(src, as_version=4)
    km = KernelManager(kernel_name="python3")
    km.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(
        nb, km=km, timeout=300, resources={"metadata": {"path": str(src.parent)}}
    )
    client.execute()
    nbformat.write(nb, a.output)
    print("Executed all notebook cells successfully.")


if __name__ == "__main__":
    main()
