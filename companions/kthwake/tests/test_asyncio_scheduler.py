"""Run with python -m unittest discover -s tests -p test_asyncio_scheduler.py after installing KthWake."""
import asyncio
import unittest

from examples.asyncio_scheduler import WakeStream


class CallbackFailureTest(unittest.IsolatedAsyncioTestCase):
    async def test_remaining_changes_and_idle_expiries(self):
        loop = asyncio.get_running_loop()
        errors = []
        previous_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda loop, context: errors.append(context))
        self.addCleanup(loop.set_exception_handler, previous_handler)

        delivered = []
        finished = asyncio.Event()
        window = 1_000_000

        def notify(now, rule, active):
            delivered.append((now, rule, active))
            if rule == 0:
                raise RuntimeError("subscriber failed")
            if rule == 2 and not active:
                finished.set()

        stream = WakeStream([(1, window), (1, window), (1, 2 * window)], notify)
        self.addCleanup(stream.close)
        stream.arrivals()
        await asyncio.wait_for(finished.wait(), timeout=5)
        start = delivered[0][0]
        self.assertCountEqual(delivered, [
            (start, 0, True), (start, 1, True), (start, 2, True),
            (start + window, 0, False), (start + window, 1, False),
            (start + 2 * window, 2, False),
        ])
        self.assertEqual([(e["time_ns"], e["rule"], e["active"]) for e in errors],
                         [(start, 0, True), (start + window, 0, False)])
        self.assertTrue(all(isinstance(e["exception"], RuntimeError) for e in errors))
        self.assertIsNone(stream.index.next_expiry())
        self.assertIsNone(stream.timer)
