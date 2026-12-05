from __future__ import annotations

from typing import Optional

import redis
from redis.exceptions import ResponseError

from src.config import settings
from src.schemas import Transcript


class RedisStreamQueue:
    """
    At-least-once delivery queue backed by Redis Streams Consumer Groups.
    Supports XADD, XREADGROUP, XACK, and XAUTOCLAIM for crash recovery.
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        stream_key: Optional[str] = None,
        consumer_group: Optional[str] = None,
    ) -> None:
        self.redis_url = redis_url or settings.redis_url
        self.stream_key = stream_key or settings.redis_stream_key
        self.consumer_group = consumer_group or settings.redis_consumer_group
        self.client = redis.Redis.from_url(self.redis_url, decode_responses=True)

    def ensure_group(self) -> None:
        try:
            self.client.xgroup_create(
                name=self.stream_key,
                groupname=self.consumer_group,
                id="0",
                mkstream=True,
            )
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def enqueue(self, transcript: Transcript) -> str:
        msg_id = self.client.xadd(
            self.stream_key,
            {"payload": transcript.model_dump_json()},
        )
        return str(msg_id)

    def read_batch(
        self,
        consumer_name: str,
        count: int = 20,
        block_ms: int = 1000,
    ) -> list[tuple[str, str]]:
        """Reads new (never-delivered) messages for this consumer group."""
        resp = self.client.xreadgroup(
            groupname=self.consumer_group,
            consumername=consumer_name,
            streams={self.stream_key: ">"},
            count=count,
            block=block_ms,
        )
        items: list[tuple[str, str]] = []
        if not resp:
            return items
        for _stream, entries in resp:
            for msg_id, fields in entries:
                items.append((str(msg_id), fields.get("payload", "")))
        return items

    def claim_stale(
        self,
        consumer_name: str,
        min_idle_ms: int = 15000,
        count: int = 20,
    ) -> list[tuple[str, str]]:
        """
        Reclaims messages left unacknowledged by crashed workers via XAUTOCLAIM.
        """
        result = self.client.xautoclaim(
            name=self.stream_key,
            groupname=self.consumer_group,
            consumername=consumer_name,
            min_idle_time=min_idle_ms,
            start_id="0-0",
            count=count,
        )
        # redis-py returns (next_start_id, [(msg_id, fields), ...], deleted_ids)
        claimed_entries = result[1] if len(result) > 1 else []
        return [(str(msg_id), fields.get("payload", "")) for msg_id, fields in claimed_entries]

    def ack(self, message_id: str) -> None:
        self.client.xack(self.stream_key, self.consumer_group, message_id)

    def pending_count(self) -> int:
        info = self.client.xpending(self.stream_key, self.consumer_group)
        return int(info.get("pending", 0)) if isinstance(info, dict) else 0
