"""Alias académique (Étape 6.1 / 6.2) : délègue à check_drift.py et retrain_pipeline.py."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve()


def main() -> None:
    if "--pipeline" in sys.argv:
        sys.argv = [str(HERE.parent.parent / "retrain_pipeline.py"), *[
            a for a in sys.argv[1:] if a != "--pipeline"
        ]]
        runpy.run_path(str(HERE.parent.parent / "retrain_pipeline.py"), run_name="__main__")
        return
    sys.argv[0] = str(HERE.parent / "check_drift.py")
    runpy.run_path(str(HERE.parent / "check_drift.py"), run_name="__main__")


if __name__ == "__main__":
    main()
