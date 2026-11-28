def pytest_configure(config):
    config.addinivalue_line(
        "markers", "checkpoint: needs the released LeVJEPA checkpoint (LEVJEPA_REPO, LEVJEPA_CKPT)"
    )
