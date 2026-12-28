# Independent encoding of PROTOCOL.md, to check the C wire layout. Prints the constants used in test_proto.c.
import hashlib, hmac, struct

key = bytes(range(32))
payload = struct.pack("<IfffBBH", 0x01020304, 0.5, -1.25, 15.0, 1, 1, 42)
head = struct.pack("<2sBBIIQHH", b"OL", 1, 0x20, 0xAABBCCDD, 7, 0x1122334455667788, len(payload), 0)
msg = head + payload
msg += hmac.new(key, msg, hashlib.sha256).digest()[:16]
print(msg.hex())

# HEALTH, every field a different value
health = struct.pack("<HHiHH12I", 6, 1, -3, 0x0145, 8, *range(101, 113))
head = struct.pack("<2sBBIIQHH", b"OL", 1, 0x14, 0xAABBCCDD, 9, 0x1122334455667788, len(health), 0)
msg = head + health
msg += hmac.new(key, msg, hashlib.sha256).digest()[:16]
print(msg.hex())
