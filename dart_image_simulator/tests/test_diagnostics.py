from pathlib import Path

from dart_sim.errors import DartSimError


def test_chinese_diagnostic_contains_stable_code_and_path_context(tmp_path: Path):
    final_path = tmp_path / "output" / "spice_kernels" / "dart_v04.tm"
    error = DartSimError(
        code="SPICE-E002",
        message_zh="未找到任务内核文件",
        context={
            "配置值": "output/spice_kernels/dart_v04.tm",
            "解析基准": str(tmp_path),
            "最终路径": str(final_path),
        },
        suggestion_zh="检查 missions/dart.yaml 中的 kernels_root。",
    )

    text = str(error)
    assert "[SPICE-E002] 未找到任务内核文件" in text
    assert f"最终路径：{final_path}" in text
    assert "建议：检查 missions/dart.yaml" in text
    assert error.to_dict()["code"] == "SPICE-E002"
    assert error.to_dict()["context"]["最终路径"] == str(final_path)
