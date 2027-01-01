import logging
import os
import time
from collections import defaultdict
from enum import Enum
from multiprocessing import Queue, get_context
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from multiprocessing.sharedctypes import Synchronized as BaseValue
from queue import Empty, Full
from typing import Any, Iterable, Type

from qdrant_client.context_headers import get_context_headers, headers

# Single item should be processed in less than:
processing_timeout = 10 * 60  # seconds

# items in flight per worker, a batch of points each for uploads: those not sent yet wait in the
# main process, so lazy inputs are read that far ahead. Workers need only a few waiting
MAX_INTERNAL_BATCH_SIZE = 64


class QueueSignals(str, Enum):
    stop = "stop"
    confirm = "confirm"
    error = "error"


class Worker:
    @classmethod
    def start(cls, *args: Any, **kwargs: Any) -> "Worker":
        raise NotImplementedError()

    def process(self, items: Iterable[Any]) -> Iterable[Any]:
        raise NotImplementedError()


def _worker(
    worker_class: Type[Worker],
    input_queue: Queue,
    output_queue: Queue,
    num_active_workers: BaseValue,
    worker_id: int,
    kwargs: dict[str, Any] | None = None,
    context_headers: dict[str, str] | None = None,
) -> None:
    """
    A worker that pulls data pints off the input queue, and places the execution result on the output queue.
    When there are no data pints left on the input queue, it decrements
    num_active_workers to signal completion.
    """

    if kwargs is None:
        kwargs = {}

    logging.info(f"Reader worker: {worker_id} PID: {os.getpid()}")
    try:
        # Keep going until you get an item that's None.
        def input_queue_iterable() -> Iterable[Any]:
            while True:
                item = input_queue.get()
                if item == QueueSignals.stop:
                    break
                yield item

        # context variables don't reach spawn/forkserver workers: restore the caller's headers
        with headers(context_headers or {}):
            worker = worker_class.start(**kwargs)
            for processed_item in worker.process(input_queue_iterable()):
                output_queue.put(processed_item)
    except Exception as e:  # pylint: disable=broad-except
        logging.exception(e)
        # Send the error as text: strings always pickle, arbitrary exceptions may not.
        # Without it the main process can only report a generic termination, hiding
        # e.g. the server's response behind a parallel upload failure.
        error_message = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
        # Keep it short: a message larger than the pipe buffer would block this worker
        # on exit while the parent is still waiting to send stop signals.
        output_queue.put((QueueSignals.error, error_message[:2000]))
    finally:
        # It's important that we close and join the queue here before
        # decrementing num_active_workers. Otherwise our parent may join us
        # before the queue's feeder thread has passed all buffered items to
        # the underlying pipe resulting in a deadlock.
        #
        # See:
        # https://docs.python.org/3.6/library/multiprocessing.html?highlight=process#pipes-and-queues
        # https://docs.python.org/3.6/library/multiprocessing.html?highlight=process#programming-guidelines
        input_queue.close()
        output_queue.close()
        input_queue.join_thread()
        output_queue.join_thread()

        with num_active_workers.get_lock():
            num_active_workers.value -= 1

        logging.info(f"Reader worker {worker_id} finished")


class ParallelWorkerPool:
    """Process-based worker pool that streams items through `Worker` subclasses.

    Spawns `num_workers` child processes via `multiprocessing`. Items pushed onto
    the input queue are picked up by any free worker; results return on the output
    queue. Backpressure is bounded by `num_workers * max_internal_batch_size`.

    Three map variants:

    - `unordered_map` — yields in completion order.
    - `semi_ordered_map` — same, but each result carries its source index.
    - `ordered_map` — yields in input order (buffers out-of-order results).

    Worker failures surface as `QueueSignals.error` carrying the worker exception
    as text, causing the active map call to raise `RuntimeError` with that text
    after terminating remaining workers. Drain the map
    generator, or close it (an early close terminates the workers), so cleanup
    runs in the `finally` block; relying on `__del__` for cleanup is a fallback only.
    """

    def __init__(
        self,
        num_workers: int,
        worker: Type[Worker],
        start_method: str | None = None,
        max_internal_batch_size: int = MAX_INTERNAL_BATCH_SIZE,
    ):
        if num_workers < 0:
            raise ValueError(f"Number of workers must be non-negative, got {num_workers}")
        # 0 means one worker per core, as in ModelEmbedder
        if num_workers == 0:
            num_workers = os.cpu_count() or 1
        self.worker_class = worker
        self.num_workers = num_workers
        self.input_queue: Queue | None = None
        self.output_queue: Queue | None = None
        self.ctx: BaseContext = get_context(start_method)
        self.processes: list[BaseProcess] = []
        self.queue_size = self.num_workers * max_internal_batch_size
        self.emergency_shutdown = False
        self.num_active_workers: BaseValue | None = None
        # Output drained while sending stop signals (see _put_stop_signal):
        # results still to yield, and a worker error to raise after them.
        self._pending_results: list[Any] = []
        self._pending_error: Any = None

    def start(self, **kwargs: Any) -> None:
        self._pending_results = []
        self._pending_error = None
        self.input_queue = self.ctx.Queue(self.queue_size)
        # An emergency shutdown unblocks the feeder thread with EPIPE (see unordered_map), let it
        # exit quietly instead of printing a traceback. ProcessPoolExecutor does the same.
        self.input_queue._ignore_epipe = True  # type: ignore[attr-defined]
        self.output_queue = self.ctx.Queue(self.queue_size)

        ctx_value = self.ctx.Value("i", self.num_workers)
        assert isinstance(ctx_value, BaseValue)
        self.num_active_workers = ctx_value

        context_headers = get_context_headers()

        for worker_id in range(0, self.num_workers):
            assert hasattr(self.ctx, "Process")
            process = self.ctx.Process(
                target=_worker,
                args=(
                    self.worker_class,
                    self.input_queue,
                    self.output_queue,
                    self.num_active_workers,
                    worker_id,
                    kwargs.copy(),
                    context_headers,
                ),
            )
            process.start()
            self.processes.append(process)

    def unordered_map(self, stream: Iterable[Any], *args: Any, **kwargs: Any) -> Iterable[Any]:
        completed = False
        try:
            self.start(**kwargs)

            assert self.input_queue is not None, "Input queue was not initialized"
            assert self.output_queue is not None, "Output queue was not initialized"

            pushed = 0
            read = 0
            for item in stream:
                self.check_worker_health()
                if pushed - read < self.queue_size:
                    try:
                        out_item = self.output_queue.get_nowait()
                    except Empty:
                        out_item = None
                else:
                    try:
                        out_item = self._get_output()
                    except Empty as e:
                        self.join_or_terminate()
                        raise e

                if out_item is not None:
                    self._raise_if_worker_error(out_item)
                    yield out_item
                    read += 1
                self.input_queue.put(item)
                pushed += 1

            for _ in range(self.num_workers):
                if not self._put_stop_signal():
                    break

            while read < pushed or self._pending_results or self._pending_error is not None:
                if self._pending_results:
                    # Drained while sending stop signals; yield in queue order,
                    # ahead of any error drained after them.
                    out_item = self._pending_results.pop(0)
                elif self._pending_error is not None:
                    self._raise_if_worker_error(self._pending_error)
                else:
                    out_item = self._get_output()
                self._raise_if_worker_error(out_item)
                yield out_item
                read += 1

            # Workers can still be flushing output after every expected result
            # was read: on an empty stream, for example, workers that failed in
            # start() have error envelopes queued while read == pushed == 0.
            # Joining without reading would hang once that output fills the
            # pipe and blocks them in join_thread(), so keep draining until
            # they finish. The short timeout keeps a worker exit that produces
            # no output from delaying the caller.
            while any(process.is_alive() for process in self.processes):
                try:
                    out_item = self.output_queue.get(timeout=0.05)
                except Empty:
                    self.check_worker_health()
                    continue
                self._raise_if_worker_error(out_item)
                yield out_item
                read += 1
            # Anything flushed just before a worker exited may still be queued.
            while True:
                try:
                    out_item = self.output_queue.get_nowait()
                except Empty:
                    break
                self._raise_if_worker_error(out_item)
                yield out_item
                read += 1
            completed = True
        finally:
            if completed:
                self.join()
            else:
                # The generator may stop before the input stream is exhausted (for example,
                # when the stream raises or the caller stops iterating). In that case workers
                # have not necessarily received their stop signals and a normal join would
                # wait forever for processes blocked on the input queue.
                self.join_or_terminate()
                # Nothing reads the input pipe anymore, so the feeder thread can be stuck
                # writing to it, holding every item it hasn't sent. On POSIX, closing our
                # read end fails that write with EPIPE; Windows also needs to cancel the send.
                if self.input_queue is not None:
                    terminate_broken = getattr(self.input_queue, "_terminate_broken", None)
                    if terminate_broken is not None:
                        terminate_broken()
                    else:
                        # Best effort on older Python. Windows before Python 3.12.1
                        # can still leave a feeder blocked in send_bytes().
                        self.input_queue._reader.close()  # type: ignore[attr-defined]
            # start() can fail before either queue has been allocated. Clean up only
            # initialized queues, without masking the original startup exception.
            for queue in (self.input_queue, self.output_queue):
                if queue is not None:
                    queue.close()
                    if self.emergency_shutdown:
                        queue.cancel_join_thread()
                    else:
                        queue.join_thread()

    def semi_ordered_map(self, stream: Iterable[Any], *args: Any, **kwargs: Any) -> Iterable[Any]:
        return self.unordered_map(enumerate(stream), *args, **kwargs)

    def ordered_map(self, stream: Iterable[Any], *args: Any, **kwargs: Any) -> Iterable[Any]:
        buffer = defaultdict(int)
        next_expected = 0

        for idx, item in self.semi_ordered_map(stream, *args, **kwargs):
            buffer[idx] = item
            while next_expected in buffer:
                yield buffer.pop(next_expected)
                next_expected += 1

    @staticmethod
    def _is_worker_error(out_item: Any) -> bool:
        # Identity, not equality: QueueSignals is a str enum, so a successful
        # ("error", value) result would match the envelope by equality.
        return out_item is QueueSignals.error or (
            isinstance(out_item, tuple)
            and len(out_item) == 2
            and out_item[0] is QueueSignals.error
        )

    def _raise_if_worker_error(self, out_item: Any) -> None:
        """Raise `RuntimeError` carrying the worker's error text, if `out_item` is one."""
        if (
            isinstance(out_item, tuple)
            and len(out_item) == 2
            and out_item[0] is QueueSignals.error
        ):
            self.join_or_terminate()
            # Keep the historical prefix so existing `except` blocks and message
            # matching keep working; append what actually failed in the worker.
            raise RuntimeError(f"Thread unexpectedly terminated: {out_item[1]}")
        if out_item is QueueSignals.error:
            self.join_or_terminate()
            raise RuntimeError("Thread unexpectedly terminated")

    def _drain_output(self) -> bool:
        """
        Move available output into `_pending_results`, stopping at a worker error.

        Returns True if an error is pending in `_pending_error`, to be raised
        once the results drained ahead of it have been yielded.
        """
        if self.output_queue is None:
            return self._pending_error is not None
        while True:
            try:
                out_item = self.output_queue.get_nowait()
            except Empty:
                return self._pending_error is not None
            if self._is_worker_error(out_item):
                self._pending_error = out_item
                return True
            self._pending_results.append(out_item)

    def _get_output(self) -> Any:
        """
        Wait for output, checking worker health after each one-second queue timeout.
        A worker that dies without reporting an error (e.g. killed by the OOM killer)
        would otherwise leave us waiting the whole timeout for results that never come.
        Successful reads do not scan the workers.
        """
        assert self.output_queue is not None, "Output queue was not initialized"
        deadline = time.monotonic() + processing_timeout
        while True:
            remaining = deadline - time.monotonic()
            try:
                return self.output_queue.get(timeout=min(1.0, max(0.0, remaining)))
            except Empty:
                pass
            # outside the except block, so a worker crash isn't reported as raised while handling Empty
            self.check_worker_health()
            if remaining <= 1.0:
                raise Empty

    def _put_stop_signal(self) -> bool:
        """
        Send a stop signal, failing instead of blocking forever if no worker is left to make room.

        Returns False if a worker error is pending instead; the caller yields
        any drained results and then raises it.
        """
        assert self.input_queue is not None, "Input queue was not initialized"
        while True:
            try:
                self.input_queue.put(QueueSignals.stop, timeout=1.0)
                return True
            except Full:
                pass
            # Workers that failed (e.g. in start(), consuming no input) block in
            # join_thread() until their error text is read: the per-worker cap
            # bounds each message, not the total across workers, so together
            # they can fill the output pipe. Nobody then consumes input, the
            # queue stays full, and waiting here without reading output hangs.
            # Drain it: results are retained for the caller to yield, and an
            # error ends stop signalling.
            if self._drain_output():
                return False
            self.check_worker_health()
            # A worker that fails to start reports an error and exits with code 0, which the health
            # check accepts. While the queue is full no worker can have taken a stop signal yet, so
            # if none is alive, nothing will ever make room.
            if not any(process.is_alive() for process in self.processes):
                if not self._drain_output():
                    self._pending_error = QueueSignals.error
                return False

    def check_worker_health(self) -> None:
        """
        Checks if any worker process has terminated unexpectedly
        """
        for process in self.processes:
            if not process.is_alive() and process.exitcode != 0:
                self.emergency_shutdown = True
                self.join_or_terminate()
                raise RuntimeError(
                    f"Worker PID: {process.pid} terminated unexpectedly with code {process.exitcode}"
                )

    def join_or_terminate(self, timeout: int | None = 1) -> None:
        """
        Emergency shutdown
        @param timeout:
        @return:
        """
        self.emergency_shutdown = True
        # One deadline for the whole pool: workers that can't finish (e.g. after an early close)
        # would otherwise each use up the full timeout, one after another.
        deadline = None if timeout is None else time.monotonic() + timeout
        for process in self.processes:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            process.join(timeout=remaining)
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        for process in self.processes:
            process.join(timeout=timeout)
        self.processes.clear()

    def join(self) -> None:
        for process in self.processes:
            process.join()
        self.processes.clear()

    def __del__(self) -> None:
        """
        Terminate processes if the user hasn't joined. This is necessary as
        leaving stray processes running can corrupt shared state. In brief,
        we've observed shared memory counters being reused (when the memory was
        free from the perspective of the parent process) while the stray
        workers still held a reference to them.
        For a discussion of using destructors in Python in this manner, see
        https://eli.thegreenplace.net/2009/06/12/safely-using-destructors-in-python/.
        """
        # __init__ may raise before `processes` is set
        for process in getattr(self, "processes", []):
            if process.is_alive():
                process.terminate()
