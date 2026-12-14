"""Keep project numbers unambiguous when independent experiments land together."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "orchestrator_manifest.json"
PROJECTS_DIR = ROOT / "projects"


def test_catalog_routes_each_project_once():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    total = int(manifest["total_projects"])
    harnesses = manifest["harnesses"]
    routes = [int(pid) for tiers in harnesses.values() for ids in tiers.values() for pid in ids]
    expected = list(range(1, total + 1))

    project_ids = []
    for d in sorted(PROJECTS_DIR.iterdir()):
        if not d.is_dir():
            continue
        m = re.match(r"^(\d+)_", d.name)
        if m:
            project_ids.append(int(m.group(1)))
            assert (d / "README.md").is_file(), f"missing README.md in {d.name}"

    assert sorted(routes) == expected
    assert sorted(project_ids) == expected
