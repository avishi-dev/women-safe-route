def test_core_modules_import_without_data_side_effects():
    import src.models.gat  # noqa: F401
    import src.training.loss  # noqa: F401
    import src.training.mask_features  # noqa: F401
