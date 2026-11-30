import importlib.metadata

from src.mrmr_selection import get_mrmr_package_metadata


def test_mrmr_metadata():
    metadata = get_mrmr_package_metadata()

    assert metadata["package"] == "mrmr-selection"
    assert metadata["version"] == importlib.metadata.version("mrmr-selection")
    assert metadata["relevance"] == "f"
    assert metadata["redundancy"] == "c"
    assert metadata["combination"] == "ratio"
