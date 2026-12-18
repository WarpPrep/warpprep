"""Driver-level identification shared by the CUDA backends."""

import ctypes
import uuid


def device_uuid(ordinal):
    """Read a visible device UUID as 16 bytes, including embedded zeroes."""
    if not isinstance(ordinal, int) or isinstance(ordinal, bool) or ordinal < 0:
        raise ValueError("Expected a non-negative CUDA ordinal")
    driver = ctypes.CDLL("libcuda.so.1")
    handle = ctypes.c_int()
    uid = (ctypes.c_ubyte * 16)()
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(handle), ordinal)
            or driver.cuDeviceGetUuid(ctypes.byref(uid), handle)):
        raise RuntimeError("Cannot identify the CUDA device")
    return uuid.UUID(bytes=bytes(uid))
