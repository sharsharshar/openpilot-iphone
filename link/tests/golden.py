# Independent encoding of PROTOCOL.md, to check the C wire layout. Prints the constants used in test_proto.c.
import hashlib, hmac, struct

key = bytes(range(32))
payload = struct.pack("<IfffBBH", 0x01020304, 0.5, -1.25, 15.0, 1, 1, 42)
head = struct.pack("<2sBBIIQHH", b"OL", 2, 0x20, 0xAABBCCDD, 7, 0x1122334455667788, len(payload), 0)
msg = head + payload
msg += hmac.new(key, msg, hashlib.sha256).digest()[:16]
print(msg.hex())

# HEALTH, every field a different value
health = struct.pack("<HHiHH12I", 6, 1, -3, 0x0145, 8, *range(101, 113))
head = struct.pack("<2sBBIIQHH", b"OL", 2, 0x14, 0xAABBCCDD, 9, 0x1122334455667788, len(health), 0)
msg = head + health
msg += hmac.new(key, msg, hashlib.sha256).digest()[:16]
print(msg.hex())


def datagram(version, kind, session, seq, t, body):
  msg = struct.pack("<2sBBIIQHH", b"OL", version, kind, session, seq, t, len(body), 0) + body
  return msg + hmac.new(key, msg, hashlib.sha256).digest()[:16]

# HEARTBEAT: engaged, echo_age_us, echo_t_us
print(datagram(2, 0x10, 0xAABBCCDD, 8, 0x1122334455667788, struct.pack("<B3xIQ", 1, 0x0a0b0c0d, 0x0102030405060708)).hex())
# the version 1 HELLO probe, and a version 2 bridge's answer to it
print(datagram(1, 0x01, 0, 0, 99, struct.pack("<I", 0xdeadbeef)).hex())
print(datagram(2, 0x02, 0, 0, 100, struct.pack("<I", 0xdeadbeef)).hex())
