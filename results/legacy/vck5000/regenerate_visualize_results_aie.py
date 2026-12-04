"""Execute visualize_results_aie.ipynb to refresh its plot outputs."""

import json
from pathlib import Path

from IPython.display import display


RESULTS = Path(__file__).parent
NOTEBOOK = RESULTS / "visualize_results_aie.ipynb"


def main() -> None:
    with NOTEBOOK.open() as handle:
        notebook = json.load(handle)
    namespace = {"__name__": "__main__", "__file__": str(NOTEBOOK), "display": display}
    for cell_number, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"{NOTEBOOK}:cell-{cell_number}", "exec"), namespace)


if __name__ == "__main__":
    main()
