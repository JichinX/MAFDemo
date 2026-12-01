from __future__ import annotations

from fastapi.testclient import TestClient

from main import app


client = TestClient(app)


def test_index_is_served() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "Agent Commons" in response.text


def test_health_describes_sandbox_boundary() -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "deepseek"
    assert payload["model"] == "deepseek-flash"
    assert payload["base_url"] == "https://api.deepseek.com"
    assert payload["sandbox"]["backend"] == "monty"
    assert payload["sandbox"]["is_hardware_isolated"] is False
    assert payload["sandbox"]["host_filesystem"] == "blocked"


def test_roles_expose_four_group_chat_participants() -> None:
    response = client.get("/api/roles")

    assert response.status_code == 200
    assert {role["name"] for role in response.json()} == {
        "product",
        "architect",
        "engineer",
        "reviewer",
    }

