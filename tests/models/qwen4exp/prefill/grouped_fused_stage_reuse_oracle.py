"""Pure-CPU contract oracle for grouped_fused_stage_reuse (no CUDA/model/weights).

It models the 32/256 ring mapping, exact-key retention after a confirmed chunk, no-overwrite ordering,
producer depth, unchanged fused batches, and failure/short-tail/group-reset behavior.
Run: python3 -B tests/models/qwen4exp/prefill/grouped_fused_stage_reuse_oracle.py
"""
from dataclasses import dataclass, field
from random import Random

RING = 256
STICKY = 32
DEPTH = RING - STICKY
PER = RING // 3
MAX_BATCH = 128


def slot_for(idx, active=True):
    if not active:
        return idx % RING
    if idx < STICKY:
        return RING - STICKY + idx
    return (idx - STICKY) % DEPTH


def candidate_batches(mask, seq):
    """Same expert/streamed-sequence batch walk as expert_fused.cpp (per=85, kMaxBatch=128)."""
    out = []
    k = 0
    for l, row in enumerate(mask):
        e = 0
        while e < len(row):
            e0, k0 = e, k
            while e < len(row) and e - e0 < MAX_BATCH:
                if k < len(seq) and seq[k] == (l, e):
                    if k - k0 == PER:
                        break
                    k += 1
                else:
                    assert row[e], "resident/streamed mask disagrees with sequence"
                e += 1
            assert e > e0
            out.append((l, e0, e, k0, k))
    assert k == len(seq)
    return out


def reference_batches(mask):
    out = []
    for l, row in enumerate(mask):
        start = 0
        while start < len(row):
            end = min(start + MAX_BATCH, len(row))
            missing = [e for e in range(start, end) if not row[e]]
            if len(missing) > PER:
                end = missing[PER]
            out.append((l, start, end))
            start = end
    return out


def walk_sequence(mask):
    return [(l, e) for l, row in enumerate(mask) for e, res in enumerate(row) if not res]


@dataclass(frozen=True)
class Key:
    layer: int
    expert: int
    blob: int
    stage: int
    source: int
    layout: int
    geometry: int
    bytes: int
    slot: int


@dataclass
class Retention:
    configured: bool = False
    valid: bool = False
    source: int = 0
    layout: int = 0
    geometry: int = 0
    lo: int = 0
    hi: int = 0
    keys: tuple = ()

    def configure(self, source, layout, geometry, lo, hi):
        self.configured, self.valid = True, False
        self.source, self.layout, self.geometry = source, layout, geometry
        self.lo, self.hi = lo, hi
        self.keys = ()

    def invalidate(self):
        self.valid = False
        self.keys = ()

    def matches(self, keys):
        return self.valid and len(keys) == STICKY and tuple(keys) == self.keys

    def commit(self, keys):
        if not self.configured or len(keys) != STICKY:
            self.invalidate()
        else:
            self.keys = tuple(keys)
            self.valid = True


@dataclass
class ChunkStart:
    active: bool = False
    candidate: bool = False
    keys: tuple = ()
    reuse: list = field(default_factory=list)
    jobs: list = field(default_factory=list)


def start_chunk(seq, *, eligible, retention, live_exact=True, pinned=None, source=1,
                layout=1, geometry=1, lo=0, hi=4, full_chunk=True):
    """Mirror stream.cpp start_stream() decision + job creation."""
    pinned = pinned or (lambda l, e: False)
    res = ChunkStart(reuse=[False] * len(seq))
    if not eligible or retention is None:
        if retention is not None:
            retention.invalidate()
        slots = [slot_for(i, False) for i in range(len(seq))]
        res.jobs = [(i, l, e) for i, (l, e) in enumerate(seq) if not pinned(l, e)]
        return res, slots
    if not retention.configured:
        retention.configure(source, layout, geometry, lo, hi)
    if (not full_chunk or source != retention.source or layout != retention.layout or
            geometry != retention.geometry or lo != retention.lo or hi != retention.hi or
            len(seq) < STICKY):
        retention.invalidate()
        slots = [slot_for(i, False) for i in range(len(seq))]
        res.jobs = [(i, l, e) for i, (l, e) in enumerate(seq) if not pinned(l, e)]
        return res, slots
    res.active = True
    res.candidate = True
    slots = [slot_for(i, True) for i in range(len(seq))]
    keys = []
    for i in range(STICKY):
        l, e = seq[i]
        keys.append(Key(l, e, 1000 + l * 100 + e, slots[i], source, layout, geometry,
                        1392640, slots[i]))
    res.keys = tuple(keys)
    if retention.valid:
        if retention.matches(keys) and live_exact:
            for i in range(STICKY):
                res.reuse[i] = True
        else:
            retention.invalidate()
    for i, (l, e) in enumerate(seq):
        if not res.reuse[i] and not pinned(l, e):
            res.jobs.append((i, l, e))
    return res, slots


def finish_chunk(start, retention, ok):
    if retention is None or not start.active:
        if retention is not None:
            retention.invalidate()
        return
    if ok and start.candidate and len(start.keys) == STICKY:
        retention.commit(start.keys)
    else:
        retention.invalidate()


class ConsumerSim:
    """Abstract release/issue order: no slot is overwritten before its last consumer release."""
    def __init__(self, slots, seq, batches):
        self.slots = slots
        self.seq = seq
        self.batches = batches
        self.consumed = 0
        self.pending = {}
        self.slot_key = [None] * RING
        self.slot_free = [True] * RING

    def consume(self, start):
        for l, a, b, k0, k1 in self.batches:
            assert k0 == self.consumed
            for i in range(k0, k1):
                sl = self.slots[i]
                assert not self.slot_free[sl], "consumer read a slot before issue"
                assert self.pending.get(sl) == self.seq[i]
                del self.pending[sl]
                self.slot_free[sl] = True
                self.slot_key[sl] = self.seq[i]
            self.consumed = k1


def run_pass(seq, batches, slots, reuse, *, expect_hits=None):
    sim = ConsumerSim(slots, seq, batches)
    issued = bi = 0
    while bi < len(batches):
        batch = batches[bi]
        need = batch[4]
        while issued < need:
            assert issued < sim.consumed + DEPTH, "producer exceeded conservative depth"
            sl = slots[issued]
            assert sim.slot_free[sl], "producer overwrote unreleased slot"
            sim.slot_key[sl] = seq[issued]
            sim.slot_free[sl] = False
            sim.pending[sl] = seq[issued]
            issued += 1
        for i in range(batch[3], batch[4]):
            sl = slots[i]
            assert sim.pending.get(sl) == seq[i]
            del sim.pending[sl]
            sim.slot_free[sl] = True
        sim.consumed = batch[4]
        bi += 1
    assert issued == sim.consumed == len(seq) and not sim.pending
    if expect_hits is not None:
        assert sum(reuse) == expect_hits


def run_two_chunks(mask, retention, *, nkeep=STICKY, first_ok=True, second_ok=True, live_exact=True):
    seq = walk_sequence(mask)
    batches = candidate_batches(mask, seq)
    assert [(l, a, b) for l, a, b, _, _ in batches] == reference_batches(mask)
    # First chunk: no retained state, all nonresident entries are jobs.
    st1, slots1 = start_chunk(seq, eligible=True, retention=retention, live_exact=live_exact)
    assert len(st1.reuse) == len(seq) and not any(st1.reuse)
    assert len(st1.jobs) == len(seq)
    run_pass(seq, batches, slots1, st1.reuse, expect_hits=0)
    finish_chunk(st1, retention, first_ok)
    # Second chunk: only first 32 can hit; hit jobs absent; nonsticky slots still copy.
    st2, slots2 = start_chunk(seq, eligible=True, retention=retention, live_exact=live_exact)
    expect_hits = STICKY if (first_ok and len(seq) >= STICKY and live_exact) else 0
    assert sum(st2.reuse) == expect_hits
    assert all(st2.reuse[i] for i in range(expect_hits))
    assert all(not st2.reuse[i] for i in range(STICKY, len(seq)))
    job_indices = {i for i, _, _ in st2.jobs}
    for i in range(len(seq)):
        assert (i not in job_indices) == st2.reuse[i]
    run_pass(seq, batches, slots2, st2.reuse, expect_hits=expect_hits)
    finish_chunk(st2, retention, second_ok)
    return expect_hits, len(st2.jobs)


def main():
    checks = 0
    # Mapping invariants.
    for length in (0, 1, 32, 33, 224, 256, 512, 1000):
        slots = [slot_for(i, True) for i in range(length)]
        if length >= STICKY:
            assert slots[:STICKY] == list(range(RING - STICKY, RING))
            assert all(s < DEPTH for s in slots[STICKY:])
            assert len(set(slots[:STICKY]) & set(slots[STICKY:])) == 0
        checks += 1
    # Batch identity and retention across random masks/lengths.
    rng = Random(2060728)
    for n in (32, 64):
        for layers in (1, 4, 8):
            for total in (1, 31, 85, 86, 128, 256):
                mask = [[rng.random() < 0.25 for _ in range(total)] for _ in range(layers)]
                seq = walk_sequence(mask)
                if len(seq) < STICKY:
                    continue
                ret = Retention()
                hits, jobs = run_two_chunks(mask, ret)
                assert hits == STICKY and jobs == len(seq) - STICKY
                # Exact key mismatch prevents all hits and invalidates old retention.
                st, _ = start_chunk(seq, eligible=True, retention=ret, source=2)
                assert not any(st.reuse)
                # Failed first chunk must not retain.
                ret2 = Retention()
                hits2, jobs2 = run_two_chunks(mask, ret2, first_ok=False)
                assert hits2 == 0 and jobs2 == len(seq)
                # Missing live slot prevents hits.
                ret3 = Retention()
                run_two_chunks(mask, ret3)
                st3, _ = start_chunk(seq, eligible=True, retention=ret3, live_exact=False)
                assert not any(st3.reuse)
                checks += 5
    # Short/partial chunk fallback and group/window reset.
    mask = [[False] * 40 for _ in range(4)]
    seq = walk_sequence(mask)
    ret = Retention()
    run_two_chunks(mask, ret)
    st, slots = start_chunk(seq, eligible=True, retention=ret, full_chunk=False)
    assert not st.active and not any(st.reuse) and slots == [slot_for(i, False) for i in range(len(seq))]
    assert not ret.valid
    # Producer depth and no overwrite with a complete consumer pass.
    mask = [[False] * 16 for _ in range(4)]
    seq = walk_sequence(mask)
    batches = candidate_batches(mask, seq)
    sim = ConsumerSim([slot_for(i, True) for i in range(len(seq))], seq, batches)
    issued = 0
    for batch in batches:
        while issued < batch[4]:
            assert issued < sim.consumed + DEPTH
            sl = slot_for(issued, True)
            assert sim.slot_free[sl], "producer overwrote an unreleased slot"
            sim.slot_key[sl] = seq[issued]
            sim.slot_free[sl] = False
            sim.pending[sl] = seq[issued]
            issued += 1
        for i in range(batch[3], batch[4]):
            sl = slot_for(i, True)
            assert sim.pending[sl] == seq[i]
            del sim.pending[sl]
            sim.slot_free[sl] = True
        sim.consumed = batch[4]
    assert not sim.pending and sim.consumed == len(seq)
    checks += 1
    print(f"grouped_fused_stage_reuse_oracle: {checks} checks PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
