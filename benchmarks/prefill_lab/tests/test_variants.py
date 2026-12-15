import pytest

from pcommon import variant_spec


def test_variant_spec():
    assert variant_spec("base") == dict(fp=False, engine=None, bucket=0, prefix=False, tok=False, w8=False)
    assert variant_spec("fp") == dict(fp=True, engine=None, bucket=0, prefix=False, tok=False, w8=False)
    assert variant_spec("fp+e") == dict(fp=True, engine="eager", bucket=0, prefix=False, tok=False, w8=False)
    assert variant_spec("fp+g0") == dict(fp=True, engine="graph", bucket=0, prefix=False, tok=False, w8=False)
    assert variant_spec("fp+g16+pre+tok") == dict(fp=True, engine="graph", bucket=16, prefix=True, tok=True, w8=False)
    assert variant_spec("fp+g16+w8") == dict(fp=True, engine="graph", bucket=16, prefix=False, tok=False, w8=True)
    with pytest.raises(AssertionError):
        variant_spec("fp+pre")
