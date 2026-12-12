import config


def test_config_values_are_consistent():
    assert config.QDRANT_PORT > 0
    assert config.COLLECTION_NAME
    assert 0 <= config.CHUNK_OVERLAP < config.CHUNK_SIZE
