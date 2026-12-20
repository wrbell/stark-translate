"""Mutable state for a pipeline session."""

from dataclasses import dataclass


@dataclass
class SessionState:
    broadcast_sequence: int = 0
    ws_total_connections: int = 0
    ws_total_disconnections: int = 0
    ws_send_failures: int = 0
    ws_slow_evictions: int = 0
