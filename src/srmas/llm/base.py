"""LLM client interface with an on-disk response cache.

Identical prompts can yield different outputs. The cache makes an unchanged step return
exactly the output it returned before. That is what both counterfactual replay and
selective recovery need: only steps whose inputs changed are re-sampled, so any
changes in unchanged steps are avoided. Changed prompts can still resample;
counterfactual comparisons do not remove every stochastic confounder.

A *salt* names an independent sample of the same prompt. Recovery re-executes a unit whose
prompt the cache already holds, and returning the recorded response would hide re-sampling;
bypassing the cache would make the measurement impossible to replay. Under `with
llm.sample("rec0"):` the prompt is sampled afresh the first time and recorded under the salt,
so every method that re-executes that prompt in sample rec0 sees the same response, and the
run replays later without a model. Without a salt the key is the Phase 1 key.

A salt can also be bound to another response cache (`sample_dirs`). A call under that salt is
then answered with what that cache recorded for the same prompt: an independent sample that
already exists, such as a repeat of the Phase 1 matrix. Nothing is sampled anew, and a prompt
the other cache never saw is a `CacheMiss`.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

Oracle = Callable[[], dict[str, Any]]


@dataclass
class LLMResult:
    data: dict[str, Any]
    input_tokens: int
    output_tokens: int
    cached: bool = False
    refused: bool = False
    elapsed_s: float = 0.0
    # Latency of the model requests that produced this response: the request that answered it, and
    # a first request whose answer was unusable (`unusable`), without the waits and failed attempts
    # before them (a client that cannot tell sets the whole call). For a cache hit it is what was
    # recorded then (0 if the record predates it).
    model_s: float = 0.0
    served_by: str = ""  # the model the endpoint says answered a live call (a name may be an alias)
    retries: int = 0  # attempts the client repeated before this answer (rate limits, overload, errors)
    attempt_s: float | None = None  # the answering request's own duration, when the client knows it
    # A first answer that was unusable, so the call was asked once more: that request's
    # input_tokens, output_tokens and model_s, which the totals above include.
    unusable: dict[str, Any] | None = None


@dataclass
class LLMStats:
    live_calls: int = 0
    cache_hits: int = 0
    untimed_hits: int = 0  # cache hits whose record holds no latency: model time is understated by these
    live_input_tokens: int = 0
    live_output_tokens: int = 0
    refusals: int = 0
    unusable: int = 0  # live calls answered and billed with nothing usable (cut off, not JSON)
    unusable_again: int = 0  # of those, second requests: the call failed on its second unusable answer
    # second requests of calls whose first answer was unusable, answered live or from the cache
    # (a second request the spend cap stopped, or that a replayed cache does not hold, is not one)
    asked_again: int = 0
    retried_calls: int = 0  # live calls answered only after a retry; their waits are not model time
    retries: int = 0
    served_by: dict[str, int] = field(default_factory=dict)  # model reported by the endpoint -> live calls
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "lock"}


class CacheMiss(RuntimeError):
    """Raised in cache-only mode when a prompt has no recorded response."""


class SpendCapReached(RuntimeError):
    """Raised before a model call once the calls already made have cost the cap."""


class UnusableResponse(RuntimeError):
    """A model call that was answered, and billed, with nothing usable: cut off at the token limit,
    or text that is not JSON. Its tokens count toward spend and the cap before it is raised, and
    `complete` asks once more before passing it on."""

    def __init__(self, message: str, input_tokens: int, output_tokens: int, model_s: float | None = None,
                 retries: int = 0, served_by: str = ""):
        super().__init__(message)
        self.input_tokens, self.output_tokens = input_tokens, output_tokens
        self.model_s = model_s  # the answering request's own duration, when the client knows it
        self.retries, self.served_by = retries, served_by  # as in LLMResult


class LLM:
    """Base class. Subclasses implement `_call`."""

    name = "base"

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stats = LLMStats()
        # Replay recorded responses only: a miss fails the run instead of calling the model.
        self.cache_only = False
        self._local = threading.local()
        self.sample_dirs: dict[str, Path] = {}  # salt -> a cache whose recorded responses stand in for it
        # Optional spend cap: USD, with the prices per million input and output tokens it is
        # computed at. Checked before each model call, so the overshoot is at most the calls
        # already in flight. Cache hits cost nothing.
        self.cap_usd: float | None = None
        self.usd_per_mtok: tuple[float, float] = (0.0, 0.0)
        # One lock per cache key: two tasks that issue the same prompt at once get one model call,
        # and the second reads what the first recorded, so every live result can be replayed.
        self._key_locks: dict[str, threading.Lock] = {}
        self._key_locks_guard = threading.Lock()

    def spent_usd(self) -> float:
        return (self.stats.live_input_tokens * self.usd_per_mtok[0]
                + self.stats.live_output_tokens * self.usd_per_mtok[1]) / 1e6

    @contextmanager
    def sample(self, salt: str | None) -> Iterator[None]:
        """Calls made inside draw from the independent sample named `salt` (per thread)."""
        previous = getattr(self._local, "salt", None)
        self._local.salt = salt
        try:
            yield
        finally:
            self._local.salt = previous

    def complete(self, system: str, user: str, schema: dict[str, Any],
                 oracle: Oracle | None = None, use_cache: bool = True) -> LLMResult:
        try:
            return self._complete(system, user, schema, oracle, use_cache, again=False)
        except UnusableResponse as first:
            # An answer cut off at the token limit, or not JSON, is asked for once more, as a client
            # would. The second request has a key of its own, so every method that met the same
            # unusable answer gets the same second one and the run replays. The result carries both
            # requests' tokens and model time, and the first request's alone in `unusable`; a second
            # unusable answer is passed on. The cap is checked before the second request as before
            # any other. A replayed cache that holds no second answer (the cap stopped it, or the
            # cache was recorded before calls were asked again; none of the committed caches holds
            # an unusable answer) makes the call a missing response, as any unrecorded call is.
            result = self._complete(system, user, schema, oracle, use_cache, again=True)
            result.input_tokens += first.input_tokens
            result.output_tokens += first.output_tokens
            result.model_s += first.model_s or 0.0
            result.unusable = {"input_tokens": first.input_tokens, "output_tokens": first.output_tokens,
                               "model_s": first.model_s or 0.0}
            return result

    def _complete(self, system: str, user: str, schema: dict[str, Any], oracle: Oracle | None,
                  use_cache: bool, again: bool) -> LLMResult:
        started = time.perf_counter()
        salt = getattr(self._local, "salt", None)
        borrowed = self.sample_dirs.get(salt) if salt else None
        key = hashlib.sha256(
            json.dumps([self.name, system, user, schema] + ([salt] if salt and not borrowed else [])
                       + (["asked again"] if again else []), sort_keys=True).encode()
        ).hexdigest()
        path = self.cache_dir / f"{key}.json" if self.cache_dir and use_cache else None
        if borrowed is not None:
            path = Path(borrowed) / f"{key}.json"
            if not path.exists():
                raise CacheMiss(f"sample {salt!r} has no recorded response for {key[:12]}")
        if path is None or borrowed is not None:
            return self._answer(path, started, system, user, schema, oracle, again)
        with self._key_locks_guard:
            lock = self._key_locks.setdefault(key, threading.Lock())
        with lock:
            return self._answer(path, started, system, user, schema, oracle, again)

    def _answer(self, path: Path | None, started: float, system: str, user: str, schema: dict[str, Any],
                oracle: Oracle | None, again: bool = False) -> LLMResult:
        """The recorded response at `path` if there is one, else a model call recorded there.
        `again`: this is the second request of a call whose first answer was unusable."""
        if path is not None and path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            with self.stats.lock:
                self.stats.cache_hits += 1
                self.stats.untimed_hits += "elapsed_s" not in rec
                self.stats.asked_again += again
            if "unusable" in rec:  # the sample's answer was unusable when it was recorded
                raise UnusableResponse(rec["unusable"], rec["input_tokens"], rec["output_tokens"],
                                       rec.get("elapsed_s"))
            return LLMResult(rec["data"], rec["input_tokens"], rec["output_tokens"],
                             cached=True, refused=rec.get("refused", False),
                             elapsed_s=time.perf_counter() - started,
                             model_s=rec.get("elapsed_s", 0.0))
        if self.cache_only:
            raise CacheMiss(f"no recorded response for {path.stem[:12] if path else 'an uncached call'}")
        if self.cap_usd is not None and self.spent_usd() >= self.cap_usd:
            raise SpendCapReached(f"model calls so far cost ${self.spent_usd():.2f}; the cap is ${self.cap_usd:.2f}")

        try:
            result = self._call(system, user, schema, oracle)
        except UnusableResponse as exc:
            wall = time.perf_counter() - started
            if exc.model_s is None:
                exc.model_s = wall
            self._count_live(exc.input_tokens, exc.output_tokens, exc.retries, exc.served_by, again,
                             unusable=True)
            if path is not None:  # recorded too, with its latency, so a replay meets the same answer
                self._record(path, {"unusable": str(exc), "input_tokens": exc.input_tokens,
                                    "output_tokens": exc.output_tokens,
                                    "elapsed_s": round(exc.model_s, 4), "wall_s": round(wall, 4)}
                             | ({"served_by": exc.served_by} if exc.served_by else {})
                             | ({"retries": exc.retries} if exc.retries else {}))
            raise
        result.elapsed_s = time.perf_counter() - started
        result.model_s = result.attempt_s if result.attempt_s is not None else result.elapsed_s
        self._count_live(result.input_tokens, result.output_tokens, result.retries, result.served_by, again,
                         refused=result.refused)
        if path is not None:
            self._record(path, {
                "data": result.data, "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens, "refused": result.refused,
                "elapsed_s": round(result.model_s, 4), "wall_s": round(result.elapsed_s, 4),
            } | ({"served_by": result.served_by} if result.served_by else {})
              | ({"retries": result.retries} if result.retries else {}))
        return result

    def _count_live(self, input_tokens: int, output_tokens: int, retries: int, served_by: str, again: bool,
                    unusable: bool = False, refused: bool = False) -> None:
        """A request the model answered, usable or not: it is billed, and counts toward the cap."""
        with self.stats.lock:
            s = self.stats
            s.live_calls += 1
            s.live_input_tokens += input_tokens
            s.live_output_tokens += output_tokens
            s.retried_calls += bool(retries)
            s.retries += retries
            s.refusals += int(refused)
            s.unusable += int(unusable)
            s.unusable_again += int(unusable and again)
            s.asked_again += int(again)
            if served_by:
                s.served_by[served_by] = s.served_by.get(served_by, 0) + 1

    @staticmethod
    def _record(path: Path, rec: dict[str, Any]) -> None:
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(rec), encoding="utf-8")
        tmp.replace(path)

    def _call(self, system: str, user: str, schema: dict[str, Any],
              oracle: Oracle | None) -> LLMResult:
        raise NotImplementedError


def make_llm(kind: str, cache_dir: str | Path | None = None, **kwargs: Any) -> LLM:
    if kind == "mock":
        from .mock import MockLLM
        return MockLLM(cache_dir=cache_dir)
    if kind in ("haiku", "anthropic"):
        from .anthropic_client import AnthropicLLM
        return AnthropicLLM(cache_dir=cache_dir, **kwargs)
    if kind == "triton":
        from .triton_client import TritonLLM
        return TritonLLM(cache_dir=cache_dir, **kwargs)
    if kind == "local":
        from .local_client import LocalLLM
        return LocalLLM(cache_dir=cache_dir, **kwargs)
    raise ValueError(f"unknown llm {kind!r}")
