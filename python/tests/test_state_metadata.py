"""Tests for writing structured state metadata from Python."""

from __future__ import annotations

import json
import urllib.request
from types import MappingProxyType
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from lance_context.api import AsyncContext, Context, RemoteContext


def test_add_roundtrips_state_metadata(tmp_path: Path) -> None:
    uri = str(tmp_path / "context.lance")
    ctx = Context.create(uri)

    ctx.add(
        "assistant",
        "plan step complete",
        state_metadata={
            "step": 3,
            "active_plan_id": "plan-1",
            "tokens_used": 128,
            "custom": "retrieval",
        },
    )

    records = ctx.list()
    assert records[0]["state_metadata"] == {
        "step": 3,
        "active_plan_id": "plan-1",
        "tokens_used": 128,
        "custom": "retrieval",
    }


def test_add_many_roundtrips_partial_state_metadata(tmp_path: Path) -> None:
    uri = str(tmp_path / "context.lance")
    ctx = Context.create(uri)

    ctx.add_many(
        [
            {
                "role": "user",
                "content": "first",
                "state_metadata": {"step": 1, "tokens_used": 10},
            },
            {"role": "assistant", "content": "second"},
        ]
    )

    records = ctx.list()
    assert records[0]["state_metadata"] == {
        "step": 1,
        "active_plan_id": None,
        "tokens_used": 10,
        "custom": None,
    }
    assert records[1]["state_metadata"] is None


@pytest.mark.asyncio
async def test_async_upsert_roundtrips_state_metadata(tmp_path: Path) -> None:
    ctx = await AsyncContext.create(str(tmp_path / "context.lance"))

    for step in (1, 2):
        result = await ctx.upsert(
            "assistant",
            f"step {step}",
            external_id="plan",
            state_metadata=MappingProxyType({"step": step, "tokens_used": step * 10}),
        )
        expected = {
            "step": step,
            "active_plan_id": None,
            "tokens_used": step * 10,
            "custom": None,
        }
        assert result["inserted"] is (step == 1)
        assert result["record"]["state_metadata"] == expected
        record = await ctx.get(external_id="plan")
        assert record is not None
        assert record["state_metadata"] == expected


@pytest.mark.asyncio
async def test_remote_upsert_roundtrips_state_metadata(server: str) -> None:
    request = urllib.request.Request(
        f"{server}/api/v1/contexts",
        data=json.dumps({"name": "state-metadata"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
        assert response.status == 201
    ctx = await RemoteContext.connect(server, "state-metadata")

    for step in (1, 2):
        result = await ctx.upsert(
            role="assistant",
            content=f"step {step}",
            external_id="plan",
            state_metadata=MappingProxyType({"step": step, "tokens_used": step * 10}),
        )
        expected = {
            "step": step,
            "active_plan_id": None,
            "tokens_used": step * 10,
            "custom": None,
        }
        assert result["inserted"] is (step == 1)
        assert result["record"]["state_metadata"] == expected
        record = await ctx.get(external_id="plan")
        assert record is not None
        assert record["state_metadata"] == expected
