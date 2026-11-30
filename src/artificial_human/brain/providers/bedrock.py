"""Amazon Bedrock Converse API adapter with pure-stdlib AWS SigV4 request signing.

Supports Claude, Amazon Nova, Meta Llama, and Mistral models hosted in user-owned AWS
accounts using explicit region, IAM access keys / STS temporary session credentials.
Never stores or reads global developer credentials when user credentials are provided.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import hmac
import json
import math
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from artificial_human.brain.providers.base import (
    ChatMessage,
    Generation,
    ProviderNotConfiguredError,
    ProviderRateLimitError,
    ProviderRequestError,
)


@dataclass(frozen=True, slots=True)
class BedrockCredentials:
    """User-owned AWS Bedrock credentials (IAM user or STS temporary role credentials)."""

    access_key_id: str
    secret_access_key: str
    session_token: str | None = None
    region: str = "us-east-1"

    def __post_init__(self) -> None:
        if not self.access_key_id.strip() or not self.secret_access_key.strip():
            raise ValueError("Bedrock requires non-empty AWS access_key_id and secret_access_key.")
        if not self.region.strip() or any(ch.isspace() for ch in self.region):
            raise ValueError("Bedrock AWS region must be a valid region slug (e.g. us-east-1).")


def parse_bedrock_credentials(raw_api_key: str, *, base_url: str = "") -> BedrockCredentials:
    """Parse stored encrypted Bedrock credentials from JSON or ``AKIA...:secret[:token]``."""
    raw = raw_api_key.strip()
    if not raw:
        raise ValueError("Bedrock credentials cannot be empty.")

    region = "us-east-1"
    if base_url:
        host = (urlsplit(base_url).hostname or "").strip()
        if host.startswith("bedrock-runtime.") and ".amazonaws.com" in host:
            region = host.split(".")[1]

    if raw.startswith("{"):
        data = json.loads(raw)
        return BedrockCredentials(
            access_key_id=str(data.get("access_key_id") or data.get("aws_access_key_id") or ""),
            secret_access_key=str(data.get("secret_access_key") or data.get("aws_secret_access_key") or ""),
            session_token=(str(data["session_token"]).strip() if data.get("session_token") else None),
            region=str(data.get("region") or region).strip(),
        )
    parts = raw.split(":")
    if len(parts) < 2:
        raise ValueError("Bedrock credentials must be JSON or 'access_key_id:secret_access_key[:session_token]'.")
    return BedrockCredentials(
        access_key_id=parts[0],
        secret_access_key=parts[1],
        session_token=parts[2] if len(parts) >= 3 and parts[2] else None,
        region=region,
    )


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def sign_aws_sigv4(
    *,
    method: str,
    url: str,
    body: bytes,
    credentials: BedrockCredentials,
    service: str = "bedrock",
    now: datetime | None = None,
) -> dict[str, str]:
    """Generate AWS Signature Version 4 headers using Python stdlib only."""
    timestamp = now or datetime.now(tz=UTC)
    amz_date = timestamp.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = timestamp.strftime("%Y%m%d")

    parsed = urlsplit(url)
    host = parsed.netloc
    canonical_uri = quote(parsed.path or "/", safe="/-_.~")
    canonical_querystring = parsed.query
    payload_hash = hashlib.sha256(body).hexdigest()

    headers_map: dict[str, str] = {
        "content-type": "application/json",
        "host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
    }
    if credentials.session_token:
        headers_map["x-amz-security-token"] = credentials.session_token

    sorted_keys = sorted(headers_map)
    canonical_headers = "".join(f"{k}:{headers_map[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)

    canonical_request = "\n".join([
        method.upper(),
        canonical_uri,
        canonical_querystring,
        canonical_headers,
        signed_headers,
        payload_hash,
    ])
    credential_scope = f"{date_stamp}/{credentials.region}/{service}/aws4_request"
    string_to_sign = "\n".join([
        "AWS4-HMAC-SHA256",
        amz_date,
        credential_scope,
        hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
    ])
    k_date = _hmac_sha256(("AWS4" + credentials.secret_access_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, credentials.region)
    k_service = _hmac_sha256(k_region, service)
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    out = {
        "Content-Type": "application/json",
        "X-Amz-Date": amz_date,
        "X-Amz-Content-Sha256": payload_hash,
        "Authorization": (
            f"AWS4-HMAC-SHA256 Credential={credentials.access_key_id}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        ),
    }
    if credentials.session_token:
        out["X-Amz-Security-Token"] = credentials.session_token
    return out


class BedrockConverseProvider:
    """User-scoped Amazon Bedrock Converse & ConverseStream provider adapter."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = "",
        timeout_seconds: float = 45.0,
        max_output_tokens: int = 1200,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model.strip()
        self.max_output_tokens = max(1, max_output_tokens)
        try:
            self.credentials = parse_bedrock_credentials(api_key, base_url=base_url)
        except (ValueError, TypeError) as exc:
            raise ProviderNotConfiguredError(str(exc)) from exc
        self.base_url = (
            base_url.strip().rstrip("/")
            or f"https://bedrock-runtime.{self.credentials.region}.amazonaws.com"
        )
        self._client = httpx.Client(
            timeout=timeout_seconds,
            transport=transport,
            follow_redirects=False,
        )

    def status(self) -> dict[str, object]:
        return {
            "provider": "bedrock",
            "provider_kind": "bedrock",
            "configured": bool(self.model and self.credentials.access_key_id),
            "base_url": self.base_url,
            "model": self.model,
            "region": self.credentials.region,
            "authentication_configured": True,
        }

    def _build_converse_payload(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        system_blocks: list[dict[str, str]] = []
        converse_messages: list[dict[str, Any]] = []
        for item in messages:
            if item.role == "system":
                system_blocks.append({"text": item.content})
            else:
                role = "assistant" if item.role == "assistant" else "user"
                converse_messages.append({"role": role, "content": [{"text": item.content}]})
        if not converse_messages:
            converse_messages.append({"role": "user", "content": [{"text": "Respond."}]})
        payload: dict[str, Any] = {
            "messages": converse_messages,
            "inferenceConfig": {
                "maxTokens": max_tokens,
                "temperature": round(temperature, 4),
            },
        }
        if system_blocks:
            payload["system"] = system_blocks
        if tools:
            payload["toolConfig"] = {"tools": tools}
        return payload

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> Generation:
        if not self.model:
            raise ProviderNotConfiguredError("Bedrock model ID is required.")
        if not messages:
            raise ValueError("At least one chat message is required.")
        if not math.isfinite(temperature) or not 0 <= temperature <= 1.0:
            temperature = min(1.0, max(0.0, float(temperature)))

        limit = max_tokens or self.max_output_tokens
        payload = self._build_converse_payload(
            messages,
            temperature=temperature,
            max_tokens=limit,
            tools=tools,
        )
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        encoded_model = quote(self.model, safe=".:-")
        url = f"{self.base_url}/model/{encoded_model}/converse"
        headers = sign_aws_sigv4(method="POST", url=url, body=body, credentials=self.credentials)

        resp = self._client.post(url, content=body, headers=headers)
        if resp.status_code == 429:
            raise ProviderRateLimitError("Amazon Bedrock rate limit exceeded (HTTP 429).")
        if resp.is_error:
            raise ProviderRequestError(f"Amazon Bedrock Converse error (HTTP {resp.status_code}).")
        try:
            data = resp.json()
            blocks = data["output"]["message"]["content"]
            text = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict))
            usage = data.get("usage") or {}
            in_tok = usage.get("inputTokens")
            out_tok = usage.get("outputTokens")
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderRequestError("Amazon Bedrock returned an invalid Converse payload.") from exc
        if not text.strip():
            raise ProviderRequestError("Amazon Bedrock returned an empty response.")
        return Generation(
            content=text.strip(),
            model=self.model,
            prompt_tokens=in_tok if isinstance(in_tok, int) else None,
            completion_tokens=out_tok if isinstance(out_tok, int) else None,
        )

    def stream_converse(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> list[str]:
        """Request ConverseStream and decode text deltas safely into ordered chunks."""
        limit = max_tokens or self.max_output_tokens
        payload = self._build_converse_payload(messages, temperature=temperature, max_tokens=limit)
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        encoded_model = quote(self.model, safe=".:-")
        url = f"{self.base_url}/model/{encoded_model}/converse-stream"
        headers = sign_aws_sigv4(method="POST", url=url, body=body, credentials=self.credentials)
        resp = self._client.post(url, content=body, headers=headers)
        if resp.status_code == 429:
            raise ProviderRateLimitError("Amazon Bedrock stream rate limited (HTTP 429).")
        if resp.is_error:
            raise ProviderRequestError(f"Amazon Bedrock ConverseStream error (HTTP {resp.status_code}).")
        chunks: list[str] = []
        for line in resp.text.splitlines():
            clean = line.removeprefix("data:").strip()
            if not clean or clean == "[DONE]":
                continue
            try:
                event = json.loads(clean)
            except ValueError:
                continue
            delta = (event.get("contentBlockDelta") or {}).get("delta") or {}
            if isinstance(delta.get("text"), str):
                chunks.append(delta["text"])
        return chunks

    def close(self) -> None:
        self._client.close()
