"""Run `blood lint` on the Blood runtime, bundled packages, and test packages.

The runtime only compiles as part of a bridge, so this builds each test package and lints its
`link` workspace, which includes the runtime, the generated bridge, and the packages it uses.
"""

import os
import subprocess
import tempfile
from pathlib import Path

from transfuse.build import BLOOD_VERSION, Source, build, cache_folder, find_blood

PACKAGES = Path(__file__).parents[1] / "tests/packages"
SETTINGS = '{"allow": ["large_copy_struct"]}'
"""Blood requires `Copy` to read a whole C struct from memory."""


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        os.environ["TRANSFUSE_CACHE"] = os.path.join(folder, "transfuse")
        os.environ["BLOOD_CACHE_DIR"] = os.path.join(folder, "blood")
        for path in [*PACKAGES.glob("*.blood"), *PACKAGES.glob("*/package.blood")]:
            build(Source.read(path.parent if path.name == "package.blood" else path))
        failed = False
        os.environ["BLOOD_TOOLCHAIN"] = BLOOD_VERSION
        for workspace in sorted(cache_folder().glob("*/link")):
            (workspace / "blood-lint.json").write_text(SETTINGS, encoding="utf-8")
            failed |= subprocess.run([find_blood(), "lint"], cwd=workspace).returncode != 0
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
