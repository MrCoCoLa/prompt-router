"""Unit tests for config loading, tiktoken analysis, and prompt routing decisions."""

from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr

from prompt_router.config import AppSettings, load_settings
from prompt_router.router import TargetBackend, route_request
from prompt_router.tokens import count_text_tokens


def _make_settings(**routing_overrides) -> AppSettings:
    settings = AppSettings()
    settings.cloud.api_key = SecretStr("sk-test-key")
    for k, v in routing_overrides.items():
        setattr(settings.routing, k, v)
    return settings


def test_simple_auto_routes_to_local():
    settings = _make_settings()
    msgs = [{"role": "user", "content": "Write a Python function to reverse a string."}]
    decision = route_request("auto", msgs, settings)

    assert decision.target == TargetBackend.LOCAL
    assert decision.model_name == settings.local.model
    assert decision.forced_by_prefix is False
    assert decision.analysis.total_tokens > 0


def test_long_prompt_exceeding_token_limit_routes_to_cloud():
    settings = _make_settings(max_local_tokens=50)
    long_text = " ".join(["token"] * 120)
    assert count_text_tokens(long_text) > 50

    decision = route_request("auto", [{"role": "user", "content": long_text}], settings)
    assert decision.target == TargetBackend.CLOUD
    assert decision.model_name == settings.cloud.model
    assert "token threshold exceeded" in decision.reason


def test_long_fenced_code_routes_to_cloud():
    settings = _make_settings(max_local_tokens=5000, max_code_lines=10, max_code_chars=5000)
    code_lines = "\n".join(f"x_{i} = {i}" for i in range(15))
    prompt = f"Explain this snippet:\n```python\n{code_lines}\n```"

    decision = route_request("auto", [{"role": "user", "content": prompt}], settings)
    assert decision.target == TargetBackend.CLOUD
    assert "long code snippet" in decision.reason


def test_unfenced_dense_code_routes_to_cloud():
    settings = _make_settings(max_local_tokens=5000, max_code_lines=12, max_code_chars=5000)
    code_lines = "\n".join(f"def fn_{i}(): return {i}" for i in range(18))

    decision = route_request("auto", [{"role": "user", "content": code_lines}], settings)
    assert decision.target == TargetBackend.CLOUD
    assert "long code snippet" in decision.reason


def test_russian_and_english_complexity_keywords_route_to_cloud():
    settings = _make_settings()

    for query in [
        "Предложи архитектуру микросервисов для биллинга",
        "Сделай рефакторинг этого сервиса оплаты",
        "Найди баг в этой функции синхронизации",
        "Please help with architecture and refactor of auth module",
        "Help me debug this deadlock issue",
    ]:
        decision = route_request("auto", [{"role": "user", "content": query}], settings)
        assert decision.target == TargetBackend.CLOUD, f"Expected CLOUD for {query!r}"
        assert "keyword match" in decision.reason


def test_system_prompt_keywords_do_not_trigger_cloud_for_simple_user_prompt():
    settings = _make_settings(max_local_tokens=3000)
    msgs = [
        {"role": "system", "content": "You help with architecture, refactor, and debug tasks."},
        {"role": "user", "content": "What does HTTP 204 mean?"},
    ]
    decision = route_request("auto", msgs, settings)
    assert decision.target == TargetBackend.LOCAL


def test_local_prefix_forces_local_and_strips_command():
    settings = _make_settings(max_local_tokens=10)
    original = [{"role": "user", "content": "/local Сделай полный рефакторинг и архитектуру"}]
    decision = route_request("auto", original, settings)

    assert decision.target == TargetBackend.LOCAL
    assert decision.forced_by_prefix is True
    assert decision.stripped_prefix == "/local"
    assert decision.sanitized_messages[0]["content"] == "Сделай полный рефакторинг и архитектуру"
    # Ensure caller's input list wasn't mutated in place
    assert original[0]["content"].startswith("/local")


def test_cloud_prefix_forces_cloud_and_strips_multimodal_content():
    settings = _make_settings()
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "/cloud: hi"},
            ],
        }
    ]
    decision = route_request("auto", msgs, settings)

    assert decision.target == TargetBackend.CLOUD
    assert decision.forced_by_prefix is True
    assert decision.stripped_prefix == "/cloud"
    assert decision.sanitized_messages[0]["content"][0]["text"] == "hi"


def test_explicit_model_names_override_heuristics():
    settings = _make_settings()
    msgs = [{"role": "user", "content": "hi"}]

    cloud_dec = route_request(settings.cloud.model, msgs, settings)
    assert cloud_dec.target == TargetBackend.CLOUD

    local_dec = route_request(
        settings.local.model,
        [{"role": "user", "content": "Спроектируй архитектуру системы"}],
        settings,
    )
    assert local_dec.target == TargetBackend.LOCAL


def test_load_settings_yaml_and_env_override(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
local:
  base_url: "http://127.0.0.1:11434/v1/"
  model: "llama3.2:3b"
cloud:
  base_url: "https://api.example.com/v1/"
  model: "claude-3-5-sonnet"
routing:
  max_local_tokens: 1500
""",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("CLOUD_API_KEY=sk-from-dotenv\n", encoding="utf-8")

    monkeypatch.setenv("CLOUD_MODEL", "gpt-4o-mini")
    loaded = load_settings(config_path=cfg_file, env_file=env_file)

    assert loaded.local.base_url == "http://127.0.0.1:11434/v1"
    assert loaded.local.model == "llama3.2:3b"
    assert loaded.cloud.base_url == "https://api.example.com/v1"
    assert loaded.cloud.model == "gpt-4o-mini"
    assert loaded.cloud.api_key.get_secret_value() == "sk-from-dotenv"
    assert loaded.routing.max_local_tokens == 1500
