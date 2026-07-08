import os
import tempfile
import pytest
from utils import *

server = ServerPreset.tinygemma3()


class LogReader:
    def __init__(self, path):
        self.path = path
        self.pos = 0

    def drain(self):
        with open(self.path) as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content


@pytest.fixture(autouse=True)
def create_server():
    global server
    # tinygemma3 uses SWA (n_swa > 0), which is required for the server to
    # ever create context checkpoints in the first place; a plain model like
    # tinyllama2 supports arbitrary partial KV removal and never checkpoints
    server = ServerPreset.tinygemma3()
    server.n_ctx = 1024
    server.n_batch = 16
    server.n_ubatch = 16
    server.n_slots = 1
    server.n_predict = 1
    server.temperature = 0.0
    server.server_slots = True
    server.cache_ram = 64
    server.n_ctx_checkpoints = 8
    server.checkpoint_min_step = 4
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix='.log')
    os.close(fd)
    yield


# long enough (relative to n_batch/n_ubatch = 16) that prompt processing spans
# several batches and at least one context checkpoint gets created near the end
PROMPT_A = (
    "The brave knight traveled across the mountains and rivers and forests "
    "looking for treasure in the old castle ruins near the lake and the "
    "dragon guarding it fiercely every single day and night"
)

# shares no meaningful content with PROMPT_A, forcing a genuine prompt-cache miss
PROMPT_B = (
    "Quantum electron spin lattice diffraction pattern anomaly detector "
    "calibration sequence initiated for laboratory experiment number seven"
)

# server_prompt_cache::load() used to always return true, even on a cache
# miss. With a single slot, get_available_slot() saves the slot's current
# prompt into the cache and then calls prompt_load() with the new task's
# tokens; when that "load" was actually a miss it was supposed to fall back
# to prompt_clear(). Because load() lied and returned true, prompt_clear()
# was never called, so the previous conversation's tokens and checkpoints
# were left dangling on the slot. When the new, unrelated task was then
# processed, its near-zero common prefix with the stale tokens caused every
# leftover checkpoint to be found unusable and erased one at a time, forcing
# a full prompt re-processing instead of the slot having been cleared
# up-front.
def test_new_conversation_does_not_leak_stale_checkpoints():
    global server
    server.start()
    log = LogReader(server.log_path)

    res = server.make_request("POST", "/completion", data={
        "prompt": PROMPT_A,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    logs_a = log.drain()

    # sanity check: this run must have actually produced checkpoints,
    # otherwise the test below proves nothing
    assert "created context checkpoint" in logs_a

    # a completely unrelated prompt forces the only slot to be reused via
    # LRU selection, with an update_cache pass against the prompt cache
    res = server.make_request("POST", "/completion", data={
        "prompt": PROMPT_B,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    logs_b = log.drain()

    assert "selected slot by LRU" in logs_b
    assert "updating prompt cache" in logs_b

    # the prompt cache must correctly report this as a miss ...
    assert "failed to load prompt from cache" in logs_b, (
        "expected server_prompt_cache::load() to report a miss for the "
        "unrelated prompt so the slot gets cleared; instead it appears to "
        "have reported a (bogus) hit:\n" + logs_b
    )

    # ... and the stale checkpoints from PROMPT_A must be evacuated by
    # prompt_clear() up front, not discovered one-by-one while processing
    # PROMPT_B and forcing a wasted full re-processing pass
    assert "erased invalidated context checkpoint" not in logs_b, (
        "stale checkpoints from the previous conversation leaked into the "
        "new task and were erased one at a time instead of being cleared "
        "before processing started:\n" + logs_b
    )
    assert "forcing full prompt re-processing" not in logs_b, (
        "the new task was compared against stale leftover tokens from the "
        "previous conversation instead of starting from a freshly cleared "
        "slot:\n" + logs_b
    )
