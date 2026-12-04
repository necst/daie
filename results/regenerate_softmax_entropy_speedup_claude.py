"""Execute visualize.ipynb and refresh its compact softmax/entropy speedup PDF."""

import json
import shutil
from pathlib import Path

from IPython.display import display


RESULTS = Path(__file__).parent
NOTEBOOK = RESULTS / "visualize.ipynb"
SOURCE_FIGURE = RESULTS / "plots" / "softmax_entropy_throughput_speedup_hstack.pdf"
OUTPUT_FIGURE = RESULTS / "softmax_entropy_speedup.pdf"


def main() -> None:
    with NOTEBOOK.open() as handle:
        notebook = json.load(handle)

    namespace = {"__name__": "__main__", "__file__": str(NOTEBOOK), "display": display}
    for cell_number, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        exec(compile(source, f"{NOTEBOOK}:cell-{cell_number}", "exec"), namespace)

    shutil.copy2(SOURCE_FIGURE, OUTPUT_FIGURE)


if __name__ == "__main__":
    main()
