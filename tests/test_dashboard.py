import httpx
import pytest

from app.main import app


@pytest.mark.asyncio
async def test_root_serves_admin_dashboard() -> None:
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Tomato AI | Admin" in response.text
    assert 'data-tab="overview"' in response.text
    assert 'data-tab="refund"' in response.text
