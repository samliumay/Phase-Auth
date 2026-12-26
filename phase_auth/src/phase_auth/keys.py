"""Cryptographic window key schedule for Phase-Auth.

Derives a unique 256-bit key per call direction, pair of call counters, and
discrete time window:

    k_w^(d) = HMAC-SHA256(K, d | n_X | n_Y | w)

where `d` is `b"A->B"` or `b"B->A"`, `n_X` and `n_Y` are big-endian unsigned
64-bit call counters, and `w = floor(t / T)` is a big-endian signed 64-bit
window index separated by literal `b"|"` bytes.

Security invariants:
    - Direction separation (`A->B` vs `B->A`) prevents reflection attacks (A3).
    - Call counters `(n_X, n_Y)` bind keys to one session against cross-call replay (A2).
    - Window index `w` rotates filter parameters every `T` seconds against stale replay (A2).
"""

from __future__ import annotations

import enum
import hashlib
import hmac
from dataclasses import dataclass, replace

import numpy as np


class Direction(enum.Enum):
    """Directed audio stream inside a two-way voice call."""

    A_TO_B = b"A->B"
    B_TO_A = b"B->A"

    def opposite(self) -> Direction:
        """Return the reverse call direction."""
        match self:
            case Direction.A_TO_B:
                return Direction.B_TO_A
            case Direction.B_TO_A:
                return Direction.A_TO_B


def derive_call_key(master_key: bytes, n_x: int, n_y: int) -> bytes:
    """Derive the 32-byte per-call key `K_call = HKDF-SHA256(K_master, salt=n_X|n_Y)` (RFC 5869).

    A leaked `K_call` exposes one call only. This is not forward secrecy: a leaked
    `master_key` exposes every call. The v0.1 experiments draw `CallContext.key`
    directly from the run seed and do not call this function.
    """
    if not master_key:
        raise ValueError("master_key must be non-empty bytes")
    salt = n_x.to_bytes(8, "big", signed=False) + n_y.to_bytes(8, "big", signed=False)
    prk = hmac.new(salt, master_key, hashlib.sha256).digest()  # HKDF-Extract
    # HKDF-Expand for L = 32 bytes is the single block T(1) = HMAC(PRK, info | 0x01)
    return hmac.new(prk, b"phase-auth call key" + b"\x01", hashlib.sha256).digest()


@dataclass(frozen=True)
class CallContext:
    """Shared cryptographic session state held by both endpoints of a call.

    Attributes:
        key: Per-call secret key bytes `K_call` (256-bit / 32 bytes in v0.1).
        n_x: Non-negative 64-bit call counter for endpoint X.
        n_y: Non-negative 64-bit call counter for endpoint Y.
        start_window: Absolute window index on the shared clock at sample 0.
    """

    key: bytes
    n_x: int
    n_y: int
    start_window: int  # absolute window index (shared clock) at the start of the side

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("CallContext.key must be non-empty bytes")
        if self.n_x < 0 or self.n_y < 0:
            raise ValueError(f"Call counters n_x and n_y must be non-negative, got ({self.n_x}, {self.n_y})")

    def next_call(self) -> CallContext:
        """Return a new context for the next call between the same endpoints."""
        return replace(self, n_x=self.n_x + 1, n_y=self.n_y + 1)


def window_key(ctx: CallContext, direction: Direction, w: int) -> bytes:
    """Derive the 32-byte HMAC-SHA256 key for absolute window `w`.

    Fixed-width big-endian integer fields separated by `b"|"` guarantee an
    unambiguous canonical message encoding across all counter and window values.

    Args:
        ctx: Shared call context containing secret key and call counters.
        direction: Stream direction (`A_TO_B` or `B_TO_A`).
        w: Absolute integer time-window index (signed 64-bit).

    Returns:
        32-byte HMAC-SHA256 digest used to seed window `w`'s filter generator.
    """
    msg = b"|".join(
        [
            direction.value,
            ctx.n_x.to_bytes(8, "big", signed=False),
            ctx.n_y.to_bytes(8, "big", signed=False),
            int(w).to_bytes(8, "big", signed=True),
        ]
    )
    return hmac.new(ctx.key, msg, hashlib.sha256).digest()


def keyed_rng(wkey: bytes) -> np.random.Generator:
    """Create a deterministic NumPy PCG64 generator seeded from a 32-byte window key.

    Args:
        wkey: Window key bytes produced by `window_key`.

    Returns:
        A `numpy.random.Generator` preserving all entropy bits of `wkey`.
    """
    if not wkey:
        raise ValueError("wkey must be non-empty bytes")
    return np.random.default_rng(int.from_bytes(wkey, "big"))
