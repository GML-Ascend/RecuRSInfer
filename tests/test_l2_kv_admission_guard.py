from unittest import TestCase

from recursinfer.level2.kv.admission_guard import FullPromptAdmissionGuard


class FullPromptAdmissionGuardTests(TestCase):
    def test_defers_excess_long_chunked_prefills_but_admits_hot_short_turns(self):
        guard = FullPromptAdmissionGuard(block_size=1152, decode_reserve_per_req=2, min_free_reserve=4)
        # 2 running 14336-token requests on chunk 1 (4096 computed): each still needs 13-4 = 9 blocks (18 total).
        running = [(14336, 4096), (14336, 4096)]
        # Waiting: [0] another 14336 cold (needs 13 blocks), [1] hot 2432 turn with 2304 cached (needs 1 block).
        waiting = [(14336, 0), (2432, 2304)]
        # Free blocks = 30:
        #   - cold 14336 needs 18 + 13 + (3*2 + 4) = 41 > 30 -> deferred!
        #   - hot 2432 needs 18 + 1 + (3*2 + 4) = 29 <= 30 -> admitted!
        admit, defer = guard.select_admissions(free_blocks=30, running=running, waiting=waiting)
        self.assertEqual(admit, [1])
        self.assertEqual(defer, [0])

    def test_deadlock_free_when_running_is_empty(self):
        guard = FullPromptAdmissionGuard(block_size=1152, decode_reserve_per_req=2, min_free_reserve=4)
        admit, defer = guard.select_admissions(free_blocks=5, running=[], waiting=[(14336, 0), (14336, 0)])
        self.assertEqual(admit, [0])
        self.assertEqual(defer, [1])
