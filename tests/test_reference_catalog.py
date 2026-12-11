"""Every case of the reference catalogue (rcwa/reference.py) must reproduce its published or
analytic reference within the stated tolerance."""
import pytest

from rcwa import reference


@pytest.mark.parametrize("cid", [c["id"] for c in reference.CASES])
def test_reference_case(cid):
    r = reference.run([cid])[0]
    assert r["error"] is None, r["error"]
    bad = [c for c in r["checks"] if not c["ok"]]
    assert not bad, bad


def test_catalogue_cases_cite_a_source_and_have_checks():
    ids = [c["id"] for c in reference.CASES]
    assert len(ids) == len(set(ids))
    for c in reference.CASES:
        assert c["source"] and c["modules"] and c["params"]
