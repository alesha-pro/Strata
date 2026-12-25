"""Target graph evidence in mixed verifier and proposal logs."""
import unittest

if __package__:
    from .check_dfly21 import target_replayed
else:
    from check_dfly21 import target_replayed


class VerifyReplayTest(unittest.TestCase):
    def test_same_bucket(self):
        for kind in ("DFLY", "PERSISTENT"):
            capture = f"HY4_FLASH_{kind}_GRAPH captured T=8 engaged=1 carry=0 nodes=10\n"
            replay = f"HY4_FLASH_{kind}_GRAPH replay w=8 engaged=1 position=4100\n"
            self.assertTrue(target_replayed(capture + replay, 8))
            self.assertFalse(target_replayed(replay + capture, 8))
            self.assertFalse(target_replayed(capture + replay, 4))
            self.assertFalse(target_replayed(capture + replay.replace("w=8", "w=4"), 8))
            self.assertFalse(target_replayed(capture + replay.replace("engaged=1", "engaged=0"), 8))
            for other in ("DFLY", "PERSISTENT", "DFLY_PROPOSAL", "EP_ATTN"):
                if other != kind:
                    self.assertFalse(target_replayed(capture + replay.replace(kind, other), 8))

    def test_legacy_capture(self):
        capture = "HY4_FLASH_DFLY_GRAPH captured T=8 carry=3 nodes=4397\n"
        replay = "HY4_FLASH_DFLY_GRAPH replay w=8 engaged=0 position=138\n"
        self.assertTrue(target_replayed(capture + replay, 8))
        self.assertFalse(target_replayed(capture + replay.replace("w=8", "w=4"), 8))
        self.assertFalse(target_replayed((capture + replay).replace("DFLY", "PERSISTENT"), 8))


if __name__ == "__main__":
    unittest.main()
