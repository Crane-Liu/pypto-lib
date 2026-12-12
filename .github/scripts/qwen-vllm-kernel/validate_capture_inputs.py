# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for capture staging, sampling permits and stream ownership."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _overlap_module():
    path = Path(__file__).with_name("capture_overlap.py")
    spec = importlib.util.spec_from_file_location("capture_overlap", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Completion:
    def __init__(self):
        self.complete = True
        self.records = []

    def query(self):
        return self.complete

    def record(self, stream):
        self.complete = False
        self.records.append(stream)

    def synchronize(self):
        self.complete = True


def test_capture_overlap_bounded_slots_and_backpressure():
    overlap = _overlap_module()
    ring = overlap.StageRing(_Completion, capacity=2)
    first = ring.acquire(1, 0)
    ring.staged(first, "main")
    second = ring.acquire(1, 0)
    ring.staged(second, "main")
    assert ring.acquire(1, 0) is None
    assert ring.slot_count == 2
    first.done.complete = True
    recycled = ring.acquire(1, 0)
    assert recycled is first
    assert recycled.sequence != second.sequence
    assert not recycled.snapshots


@pytest.mark.parametrize("transition", ["prefill", "batch", "reset", "exception", "stream"])
def test_capture_overlap_epoch_never_reuses_stale_anchor(transition):
    overlap = _overlap_module()
    ring = overlap.StageRing(_Completion, capacity=2)
    lease = ring.acquire(1, 0)
    ring.staged(lease, "main")
    assert ring.anchor is lease.done
    ring.invalidate(transition)
    assert ring.anchor is None
    assert ring.acquire(1, 0) is not lease
    assert lease.done.complete is False
    ring.close()
    assert lease.done.complete
    assert ring.anchor is None
    with pytest.raises(RuntimeError, match="closed"):
        ring.acquire(1, 0)


def test_capture_overlap_generation_and_stream_changes_reset_anchor():
    overlap = _overlap_module()
    ring = overlap.StageRing(_Completion, capacity=3)
    lease = ring.acquire(1, 0)
    ring.staged(lease, "main")
    ring.acquire(2, 0)
    assert ring.anchor is None
    lease = ring.acquire(2, 0)
    ring.staged(lease, "other")
    ring.acquire(2, 1)
    assert ring.anchor is None


def test_capture_overlap_identity_requires_producer_and_current_step():
    overlap = _overlap_module()
    proof = overlap.IdentityProof()
    indices = SimpleNamespace(_version=0)
    assert not proof.matches(indices, 16, 3)
    proof.produced(indices, [1] * 16, tuple(range(17)), 3)
    assert proof.matches(indices, 16, 3)
    assert not proof.matches(object(), 16, 3)
    assert not proof.matches(indices, 16, 4)
    proof.produced(indices, [1, 2], (0, 1, 3), 4)
    assert not proof.matches(indices, 2, 4)


def test_capture_overlap_identity_rejects_even_equal_shape_nonidentity():
    overlap = _overlap_module()
    proof = overlap.IdentityProof()
    indices = SimpleNamespace(_version=0)
    proof.produced(indices, [1] * 16, (0,) + tuple(range(2, 18)), 1)
    assert not proof.matches(indices, 16, 1)


def test_capture_overlap_identity_rejects_mutated_indices():
    overlap = _overlap_module()
    proof = overlap.IdentityProof()
    indices = SimpleNamespace(_version=0)
    proof.produced(indices, [1] * 16, range(17), 1)
    assert proof.matches(indices, 16, 1)
    indices._version += 1
    assert not proof.matches(indices, 16, 1)


def test_capture_overlap_identity_without_mutation_counter_falls_back():
    overlap = _overlap_module()
    proof = overlap.IdentityProof()
    indices = object()
    proof.produced(indices, [1] * 16, range(17), 1)
    assert not proof.matches(indices, 16, 1)


def test_capture_overlap_pressure_recycles_bounded_resources():
    overlap = _overlap_module()
    ring = overlap.StageRing(_Completion, capacity=4)
    for sequence in range(2000):
        slot = ring.acquire(sequence // 101, sequence // 67)
        assert slot is not None
        ring.staged(slot, "main")
        if sequence % 13 == 0:
            ring.invalidate("prefill")
        slot.done.complete = True
    assert ring.slot_count == 4
    ring.close()


@pytest.mark.parametrize("condition", ["greedy", "penalty", "mask", "bad_words", "logprobs", "processor", "namesake"])
def test_capture_overlap_sampling_fallback(condition):
    path = Path(__file__).resolve().parent
    _overlap_module()
    spec = importlib.util.spec_from_file_location("capture_inputs", path / "capture_inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metadata = SimpleNamespace(all_greedy=True, no_penalties=True, allowed_token_ids_mask=None,
                               bad_words_token_ids={}, max_num_logprobs=None,
                               logitsprocs=SimpleNamespace(non_argmax_invariant=[]))
    assert module.permits_borrowed_logits(metadata)
    if condition == "greedy":
        metadata.all_greedy = False
    elif condition == "penalty":
        metadata.no_penalties = False
    elif condition == "mask":
        metadata.allowed_token_ids_mask = torch.ones(2, dtype=torch.bool)
    elif condition == "bad_words":
        metadata.bad_words_token_ids = {0: [[1]]}
    elif condition == "logprobs":
        metadata.max_num_logprobs = 1
    elif condition == "namesake":
        processor = type("LogitBiasLogitsProcessor", (), {"biases": {}})()
        metadata.logitsprocs.non_argmax_invariant = [processor]
    else:
        metadata.logitsprocs.non_argmax_invariant = [object()]
    assert not module.permits_borrowed_logits(metadata)


@pytest.mark.parametrize("cross_stream", [False, True])
def test_capture_overlap_orders_logits_sampling_and_next_step(monkeypatch, cross_stream):
    _overlap_module()
    path = Path(__file__).with_name("capture_inputs.py")
    spec = importlib.util.spec_from_file_location("capture_inputs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trace = []
    main = SimpleNamespace(wait_event=lambda event: trace.append(("main waits", event)))
    sampler = main
    if cross_stream:
        sampler = SimpleNamespace(wait_event=lambda event: trace.append(("sampler waits", event)))
    current = main
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: current), raising=False)
    policy = module.CaptureInputs.__new__(module.CaptureInputs)
    policy.runner = SimpleNamespace(device=0)
    policy.proof = SimpleNamespace(clear=lambda: None)
    policy.main = main
    policy.slot = None
    policy.logits_ready = SimpleNamespace(record=lambda stream: trace.append(("logits", stream)))
    policy.consumer_done = SimpleNamespace(record=lambda stream: trace.append(("sampled", stream)))
    policy.consumer_recorded = False
    policy.ring = SimpleNamespace(invalidate=lambda _: None, wait_pending=lambda _: None)
    policy.fixed_decode = lambda _: False
    policy.finish()
    current = sampler
    policy.before_sampling()
    policy.sampled()
    current = main
    assert not policy.begin(None)
    expected = [("logits", main)]
    if cross_stream:
        expected.append(("sampler waits", policy.logits_ready))
    assert trace == expected + [("sampled", sampler), ("main waits", policy.consumer_done)]


def test_capture_overlap_tracks_async_output_copy_stream(monkeypatch):
    _overlap_module()
    path = Path(__file__).with_name("capture_inputs.py")
    spec = importlib.util.spec_from_file_location("capture_inputs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    main = object()
    copy_stream = object()
    recorded = []

    class Event:
        def record(self, stream):
            recorded.append(stream)

    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        current_stream=lambda _: main, Event=Event), raising=False)
    policy = module.CaptureInputs.__new__(module.CaptureInputs)
    policy.runner = SimpleNamespace(device=0, async_output_copy_stream=copy_stream)
    policy.consumer_done = Event()
    policy.consumer_recorded = False
    policy.consumer_stream = None
    policy.sampled(SimpleNamespace(async_copy_ready_event=object()))
    assert recorded == [copy_stream]
    assert policy.consumer_stream is copy_stream
    assert policy.consumer_recorded


def test_capture_overlap_abort_drains_async_output_copy_stream():
    _overlap_module()
    path = Path(__file__).with_name("capture_inputs.py")
    spec = importlib.util.spec_from_file_location("capture_inputs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    class Stream:
        def synchronize(self):
            calls.append(self.name)

    prep, main, copy_stream = (Stream() for _ in range(3))
    prep.name, main.name, copy_stream.name = "prep", "main", "copy"
    policy = module.CaptureInputs.__new__(module.CaptureInputs)
    policy.prep = prep
    policy.main = main
    policy.consumer_stream = None
    policy.runner = SimpleNamespace(async_output_copy_stream=copy_stream)
    policy.ring = SimpleNamespace(drain=lambda: calls.append("ring"))
    policy.slot = object()
    policy.proof = SimpleNamespace(clear=lambda: calls.append("proof"))
    policy.abort()
    assert calls == ["prep", "main", "copy", "ring", "proof"]
    assert policy.slot is None


def test_capture_overlap_native_fallback_releases_slot_and_anchor():
    overlap = _overlap_module()
    path = Path(__file__).with_name("capture_inputs.py")
    spec = importlib.util.spec_from_file_location("capture_inputs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = module.CaptureInputs.__new__(module.CaptureInputs)
    policy.ring = overlap.StageRing(_Completion)
    policy.main = "main"
    policy.logits_ready = _Completion()
    policy.slot = policy.ring.acquire(1, 1)
    policy.native_complete()
    assert not policy.slot.leased
    assert policy.slot.done_recorded
    assert policy.ring.anchor is None
    policy.finish()
    assert policy.slot is None


def test_capture_overlap_structured_output_rejects_borrowed_logits(monkeypatch):
    _overlap_module()
    path = Path(__file__).with_name("capture_inputs.py")
    spec = importlib.util.spec_from_file_location("capture_inputs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    waits = []
    main = SimpleNamespace(wait_event=waits.append)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: main), raising=False)
    proof = SimpleNamespace(matches=lambda *_: True, clear=lambda: None)
    runner = SimpleNamespace(record_only_verified=True, with_prefill=False,
                             input_batch=SimpleNamespace(sampling_metadata=SimpleNamespace(
                                 all_greedy=True, no_penalties=True, allowed_token_ids_mask=None,
                                 bad_words_token_ids={}, max_num_logprobs=None, logitsprocs=SimpleNamespace(non_argmax_invariant=[]))))
    policy = module.CaptureInputs.__new__(module.CaptureInputs)
    policy.runner, policy.proof = runner, proof
    policy.slot = SimpleNamespace(sequence=1)
    policy.borrow_allowed = True
    policy.counts = {"identity": 0, "gather": 0}
    output = torch.arange(32, dtype=torch.float32).view(1, 32)
    policy.runner = SimpleNamespace(device=0, input_batch=SimpleNamespace(sampling_metadata=runner.input_batch.sampling_metadata))
    policy.ring = SimpleNamespace(invalidate=lambda _: None, wait_pending=lambda _: None, acquire=lambda *_: None)
    policy.main = None
    policy.consumer_recorded = False
    policy.fixed_decode = lambda _: False
    policy.begin(SimpleNamespace(has_structured_output_requests=True))
    assert policy.borrow_allowed is False
    assert torch.equal(policy.select(output, torch.tensor([0]), output), output[[0]])
    assert policy.counts == {"identity": 0, "gather": 1}


@pytest.mark.parametrize(("slot", "eligible", "recorded", "closed", "params", "expected"), [
    (False, True, True, False, None, True),
    (True, False, True, False, None, True),
    (True, True, False, False, None, True),
    (True, True, True, True, None, True),
    (True, True, True, False, None, False),
    (True, True, True, False, SimpleNamespace(attn_params={"x": 1}, handles={}, events={}), True),
])
def test_capture_overlap_replay_barrier_falls_back_conservatively(slot, eligible, recorded, closed, params, expected):
    overlap = _overlap_module()
    assert overlap.replay_barrier_required(slot, eligible, recorded, closed, params) is expected
