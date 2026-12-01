from __future__ import annotations

from mafdemo.settings import Settings


def test_settings_read_key_from_file(monkeypatch, tmp_path) -> None:
    key_file = tmp_path / "deepseek_api_key"
    key_file.write_text("  test-secret-value\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "stale-environment-value")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")

    settings = Settings.from_env()

    assert settings.api_key == "test-secret-value"
    assert settings.provider == "deepseek"
    assert settings.base_url == "https://api.deepseek.com"
    assert settings.model == "deepseek-flash"

