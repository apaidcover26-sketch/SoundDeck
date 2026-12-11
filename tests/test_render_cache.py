"""Verify render reuse, concurrency boundaries and complete waveform coverage."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
import time
from unittest.mock import patch

import numpy as np
import pytest

from sounddeck import render_cache
from sounddeck.render_cache import RenderCache, waveform_envelope


def audio(value=0.25, frames=8):
    return np.full((frames, 2), value, dtype=np.float32), 48_000


def wait_until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("Worker did not reach the expected state")
        time.sleep(0.005)


def test_hit_reuses_readonly_result_without_freezing_or_aliasing_source():
    cache = RenderCache()
    source, rate = audio()
    before = source.copy()
    first = cache.get_or_render("clip", lambda: (source, rate))
    second = cache.get_or_render("clip", lambda: pytest.fail("Hit recalculated the audio"))
    assert first is second
    assert not first[0].flags.writeable
    assert first[0].flags.c_contiguous
    assert source.flags.writeable
    assert not np.shares_memory(source, first[0])
    np.testing.assert_array_equal(source, before)
    source[0] = 0.75
    assert first[0][0, 0] == 0.25
    with pytest.raises(ValueError):
        first[0][0, 0] = 0.5
    assert (cache.hits, cache.misses, cache.bytes_used) == (1, 1, before.nbytes)


def test_detaching_cancelled_pending_render_keeps_finished_cache_and_new_owner():
    cache = RenderCache()
    ready = cache.get_or_render("ready", audio)
    started, release = Event(), Event()
    def stale():
        started.set()
        assert release.wait(5)
        raise RuntimeError("cancelled old render")
    with ThreadPoolExecutor(max_workers=2) as pool:
        old = pool.submit(cache.get_or_render, "same", stale)
        assert started.wait(5)
        cache.discard_pending()
        fresh = cache.get_or_render("same", lambda: audio(0.5))
        assert cache.get_or_render("ready", lambda: pytest.fail("Completed cache lost")) is ready
        release.set()
        with pytest.raises(RuntimeError, match="cancelled old"):
            old.result(5)
    assert cache.get_or_render("same", lambda: pytest.fail("New owner removed by old failure")) is fresh
    assert cache.misses == 3


def test_float64_strided_result_is_owned_contiguous_float32():
    cache = RenderCache()
    source = np.arange(24, dtype=np.float64).reshape(12, 2)[::2]
    result, rate = cache.get_or_render("strided", lambda: (source, 44_100))
    assert result.dtype == np.float32
    assert rate == 44_100
    assert result.flags.c_contiguous
    np.testing.assert_array_equal(result, source)
    assert source.flags.writeable


def test_lru_recency_and_entry_budget():
    cache = RenderCache(max_entries=2)
    cache.get_or_render("a", audio)
    cache.get_or_render("b", audio)
    cache.get_or_render("a", audio)
    cache.get_or_render("c", audio)
    cache.get_or_render("a", lambda: pytest.fail("Recently used item was evicted"))
    cache.get_or_render("b", audio)
    assert cache.misses == 4
    assert cache.hits == 2
    assert cache.bytes_used == 2 * audio()[0].nbytes


def test_byte_budget_and_oversized_result_does_not_evict_useful_items():
    cache = RenderCache(max_bytes=128, max_entries=4)
    cache.get_or_render("a", audio)
    cache.get_or_render("b", audio)
    assert cache.bytes_used == 128
    oversized, _ = cache.get_or_render("large", lambda: audio(frames=100))
    assert oversized.nbytes > cache.max_bytes
    assert not oversized.flags.writeable
    assert cache.bytes_used == 128
    cache.get_or_render("a", lambda: pytest.fail("Oversized item displaced the cache"))
    cache.get_or_render("c", audio)
    assert cache.bytes_used == 128
    cache.get_or_render("b", audio)
    cache.get_or_render("large", lambda: audio(frames=100))
    assert cache.misses == 6


@pytest.mark.parametrize("kwargs", [{"max_entries": 0}, {"max_bytes": 0}])
def test_zero_budget_does_not_retain_audio(kwargs):
    cache = RenderCache(**kwargs)
    cache.get_or_render("a", audio)
    cache.get_or_render("a", audio)
    assert cache.bytes_used == 0
    assert cache.misses == 2


def test_concurrent_same_key_runs_factory_once():
    cache = RenderCache()
    start = Barrier(8)
    entered, release = Event(), Event()

    def factory():
        entered.set()
        assert release.wait(5)
        return audio()

    def caller():
        start.wait(5)
        return cache.get_or_render("shared", factory)

    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = [pool.submit(caller) for _ in range(8)]
        assert entered.wait(5)
        try:
            wait_until(lambda: cache.hits == 7)
        finally:
            release.set()
        results = [task.result(timeout=5) for task in tasks]
    assert cache.misses == 1
    assert all(result is results[0] for result in results)


def test_different_keys_render_concurrently_outside_cache_lock():
    cache = RenderCache()
    inside = Barrier(2)

    def factory():
        inside.wait(5)
        return audio()

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(cache.get_or_render, key, factory) for key in ("a", "b")]
        for task in tasks:
            task.result(timeout=5)
    assert cache.misses == 2


def test_failure_is_shared_and_next_request_retries():
    cache = RenderCache()
    entered, release = Event(), Event()
    error = RuntimeError("DSP failed")

    def fail():
        entered.set()
        assert release.wait(5)
        raise error

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.get_or_render, "a", fail)
        assert entered.wait(5)
        second = pool.submit(cache.get_or_render, "a", fail)
        try:
            wait_until(lambda: cache.hits == 1)
        finally:
            release.set()
        for task in (first, second):
            with pytest.raises(RuntimeError) as exc:
                task.result(timeout=5)
            assert exc.value is error
    assert cache.bytes_used == 0
    result = cache.get_or_render("a", audio)
    assert result[1] == 48_000
    assert cache.misses == 2


def test_clear_prevents_stale_render_refilling_or_replacing_new_generation():
    cache = RenderCache()
    entered, release = Event(), Event()

    def old_factory():
        entered.set()
        assert release.wait(5)
        return audio(0.1)

    with ThreadPoolExecutor(max_workers=1) as pool:
        old = pool.submit(cache.get_or_render, "same", old_factory)
        assert entered.wait(5)
        cache.clear()
        assert cache.bytes_used == 0
        fresh = cache.get_or_render("same", lambda: audio(0.9))
        release.set()
        np.testing.assert_allclose(old.result(timeout=5)[0], 0.1)
    hit = cache.get_or_render("same", lambda: pytest.fail("New generation was overwritten"))
    assert hit is fresh
    np.testing.assert_allclose(hit[0], 0.9)
    assert cache.bytes_used == fresh[0].nbytes
    cache.clear()
    assert cache.bytes_used == 0


@pytest.mark.parametrize("kwargs", [{"max_bytes": -1}, {"max_entries": -1}, {"max_bytes": 1.5}, {"max_entries": True}])
def test_invalid_budget_is_rejected(kwargs):
    with pytest.raises(ValueError):
        RenderCache(**kwargs)


@pytest.mark.parametrize("result", [(np.zeros((2, 2, 2)), 48_000), (np.zeros((2, 0)), 48_000), (np.zeros(4, dtype=np.complex64), 48_000), (np.zeros(4), 0)])
def test_invalid_render_is_not_retained(result):
    cache = RenderCache()
    with pytest.raises(ValueError):
        cache.get_or_render("bad", lambda: result)
    assert cache.bytes_used == 0
    assert cache.get_or_render("bad", audio)[1] == 48_000
    assert cache.misses == 2


def reference_envelope(source, points):
    source = np.asarray(source)
    if source.ndim == 1:
        source = source[:, None]
    width = max(1, (len(source) + points - 1) // points)
    return np.array([np.abs(source[start:start + width].astype(np.float32)).max() for start in range(0, len(source), width)], dtype=np.float32)


@pytest.mark.parametrize("frames,points", [(0, 1200), (1, 1200), (3, 1), (1200, 1200), (1201, 1200), (480_013, 1200)])
def test_waveform_matches_exact_bins_and_covers_every_frame(frames, points):
    source = np.random.default_rng(43).normal(size=(frames, 2)).astype(np.float32)
    expected = reference_envelope(source, points)
    result = waveform_envelope(source, points)
    assert result.dtype == np.float32
    assert len(result) <= points
    np.testing.assert_array_equal(result, expected)


def test_waveform_includes_tail_and_other_channel_peak():
    source = np.zeros((1201, 2), dtype=np.float32)
    source[-1, 1] = -0.999
    result = waveform_envelope(source, 1200)
    assert result[-1] == np.float32(0.999)
    assert result.max() == np.float32(0.999)


def test_waveform_handles_noncontiguous_mono_and_integer_minimum():
    source = np.arange(17, dtype=np.float64)[::-2]
    np.testing.assert_array_equal(waveform_envelope(source, 4), reference_envelope(source, 4))
    samples = np.array([-32768, 0, 32767], dtype=np.int16)
    np.testing.assert_array_equal(waveform_envelope(samples, 3), [32768, 0, 32767])


def test_waveform_scratch_budget_even_for_one_very_large_bin():
    source = np.random.default_rng(7).normal(size=(1_200_017, 2)).astype(np.float32)
    original_empty = np.empty
    allocated = []

    def record_empty(*args, **kwargs):
        result = original_empty(*args, **kwargs)
        allocated.append(result.nbytes)
        return result

    with patch.object(render_cache.np, "empty", side_effect=record_empty):
        result = waveform_envelope(source, max_points=1)
    assert max(allocated) <= 8 * 1024 * 1024
    np.testing.assert_array_equal(result, [np.abs(source).max()])


@pytest.mark.parametrize("points", [0, -1, 2.5, True])
def test_waveform_rejects_invalid_point_limits(points):
    with pytest.raises(ValueError):
        waveform_envelope(np.zeros((1, 2)), points)


@pytest.mark.parametrize("source", [np.zeros((2, 2, 2)), np.zeros((2, 0)), np.zeros(2, dtype=np.complex64)])
def test_waveform_rejects_invalid_audio_shapes(source):
    with pytest.raises(ValueError):
        waveform_envelope(source)
