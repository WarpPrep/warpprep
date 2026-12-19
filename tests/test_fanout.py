from unittest import TestCase
import numpy as np

from warpprep.runtime.fanout import share_frames


class SharingTests(TestCase):
    def test_read_once(self):
        seen = []

        def source():
            for i in range(9):
                seen.append(i)
                yield np.full((2, 3, 4), i)

        def consume(frames):
            result = []
            for frame in frames:
                self.assertFalse(frame.flags.writeable)
                result.append(int(frame[0, 0, 0]))
            return result

        answers, stats = share_frames(source(), [consume] * 3, depth=1)
        self.assertEqual(seen, list(range(9)))
        self.assertEqual(answers, [seen] * 3)
        self.assertEqual(stats["decoded"], 9)

    def test_consumer_failure(self):
        def broken(frames):
            next(frames)
            raise OSError("write fault")

        with self.assertRaisesRegex(OSError, "write fault"):
            share_frames((np.ones(8) for _ in range(100)), [list, broken, list], depth=1)

    def test_premature_return(self):
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            share_frames([np.ones(8)] * 6, [next, list], depth=1)

    def test_decoder_failure(self):
        def broken():
            yield np.ones(8)
            raise EOFError("short read")

        with self.assertRaisesRegex(EOFError, "short read"):
            share_frames(broken(), [list, list])

    def test_empty(self):
        with self.assertRaises(ValueError):
            share_frames((), [list], depth=0)
        answers, stats = share_frames((), [list, list])
        self.assertEqual(answers, [[], []])
        self.assertEqual(stats["decoded"], 0)
