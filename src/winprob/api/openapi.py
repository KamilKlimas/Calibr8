import json
import sys
from pathlib import Path

from winprob.api.app import create_app
from winprob.paths import PROJECT_ROOT

OPENAPI_PATH = PROJECT_ROOT / "web" / "openapi.json"


def openapi_json() -> str:
    """The contract the frontend types are generated from; built without loading."""
    return json.dumps(create_app().openapi(), indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else OPENAPI_PATH
    path.write_text(openapi_json(), encoding="utf-8", newline="\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
