"""Keep project numbers unambiguous when independent experiments land together."""

import json

from scripts import update_readme as catalog


def test_catalog_routes_each_project_once():
    total, projects = catalog.collect_projects()
    harnesses = json.loads(catalog.MANIFEST_PATH.read_text())["harnesses"]
    routes = [pid for tiers in harnesses.values() for ids in tiers.values() for pid in ids]
    expected = list(range(1, total + 1))
    assert sorted(routes) == expected
    assert [project.pid for project in projects] == expected
    assert catalog.build_readme(total, projects) == catalog.README_PATH.read_text()
