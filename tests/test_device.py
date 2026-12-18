import ctypes
import unittest
import uuid
from unittest.mock import patch

from warpprep.runtime.device import device_uuid


class TestDeviceUUID(unittest.TestCase):
    @patch("warpprep.runtime.device.ctypes.CDLL")
    def test_binary_remapped_uuid(self, load):
        driver = load.return_value
        driver.cuInit.return_value = 0
        expected = uuid.UUID("00112233-4455-6677-0088-99aabbccdd00")

        def get_device(address, ordinal):
            self.assertEqual(ordinal, 1)
            ctypes.cast(address, ctypes.POINTER(ctypes.c_int))[0] = 7
            return 0

        def get_uuid(address, handle):
            self.assertEqual(handle.value, 7)
            ctypes.memmove(address, expected.bytes, 16)
            return 0

        driver.cuDeviceGet.side_effect = get_device
        driver.cuDeviceGetUuid.side_effect = get_uuid
        self.assertEqual(device_uuid(1), expected)

    @patch("warpprep.runtime.device.ctypes.CDLL")
    def test_driver_errors(self, load):
        operations = ("cuInit", "cuDeviceGet", "cuDeviceGetUuid")
        for failure in operations:
            with self.subTest(failure=failure):
                for name in operations:
                    getattr(load.return_value, name).return_value = int(name == failure)
                with self.assertRaises(RuntimeError):
                    device_uuid(0)

    def test_invalid_ordinal(self):
        for ordinal in (-1, True, None, "0"):
            with self.assertRaises(ValueError):
                device_uuid(ordinal)
