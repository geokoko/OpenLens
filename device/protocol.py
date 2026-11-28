"""Glasses <-> companion wire format: 1-byte type + 4-byte length + payload.

Reply: 2 bytes (class index, confidence * 255). Kept minimal on purpose so
the bytes on the wire are dominated by the payload under test.
"""

from __future__ import annotations

import socket
import struct

MSG_FRAME = 1  # colour JPEG of the whole frame (stream baseline)
MSG_CROP = 2   # 48x48 grey JPEG face crop
MSG_BLEND = 3  # 52 uint8 blendshape scores
MSG_EVENT = 4  # a cue the glasses gave (UTF-8, e.g. "nod", "positive"): context for the phone-side assistant
HEADER = struct.Struct("!BI")


def send_msg(sock: socket.socket, kind: int, payload: bytes) -> None:
    sock.sendall(HEADER.pack(kind, len(payload)) + payload)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("companion closed the connection")
        buf += chunk
    return bytes(buf)


def recv_reply(sock: socket.socket) -> tuple[int, float]:
    label, conf = recv_exact(sock, 2)
    return label, conf / 255
