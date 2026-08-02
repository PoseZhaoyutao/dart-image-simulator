from pathlib import Path


def test_manual_covers_all_public_modes_products_and_interfaces():
    package = Path(__file__).parents[1]
    text = (package / "docs" / "USER_MANUAL_zh.md").read_text(encoding="utf-8")

    for mode in ("direct", "physical", "preset", "template", "spice"):
        assert f"`{mode}`" in text
    for product in (
        "scene_float",
        "detector_float",
        "raw_dn",
        "denoised_estimate",
    ):
        assert f"`{product}`" in text
    for command in (
        "catalog build",
        "catalog subset",
        "snr plot",
        "raw process",
        "streamlit run app.py",
    ):
        assert command in text


def test_manual_records_physical_contracts_and_open_source_boundaries():
    package = Path(__file__).parents[1]
    text = (package / "docs" / "USER_MANUAL_zh.md").read_text(encoding="utf-8")

    required = (
        "共享核心 + 双管线",
        "SNR >= 5",
        "1 ms",
        "100 ms",
        "90.003543 ms",
        "PRODUCT_ROLE=estimate",
        "truth_available=false",
        "恢复估计不能作为默认训练真值",
        "preview 不能作为科学输入",
        "SPICE-E002",
        "ADSUNet 兼容训练清单",
    )
    for phrase in required:
        assert phrase in text


def test_manual_has_ten_explicit_render_pages():
    package = Path(__file__).parents[1]
    text = (package / "docs" / "USER_MANUAL_zh.md").read_text(encoding="utf-8")

    assert text.count("<!-- PAGE -->") == 9
