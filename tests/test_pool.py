import unittest

from warpprep.runtime.series import SeriesPool


class TestPool(unittest.TestCase):
    def test_invalid_devices(self):
        for value in ((), (0, 0), (-1,), (True,)):
            with self.assertRaises(ValueError):
                SeriesPool(value)

    def test_no_early_submit(self):
        pool = SeriesPool([0])
        self.addCleanup(pool.close)
        with self.assertRaises(RuntimeError):
            pool.run([])
