from __future__ import annotations

import queue
import threading
import time


class GPUScheduler:
    """Run independent jobs across all available GPUs ; each idle GPU takes the next job."""

    def __init__(self, gpu_ids=None):
        self.gpu_ids = sorted({int(gpu) for gpu in (gpu_ids if gpu_ids is not None else [0])})
        if not self.gpu_ids:
            raise ValueError("At least one GPU is required.")

    def run_independent(self, jobs, worker_function):
        pending: queue.SimpleQueue = queue.SimpleQueue()
        for item in enumerate(jobs):
            pending.put(item)
        result_lock = threading.Lock()
        results = []
        failures = []

        def worker(gpu_id):
            # An idle GPU takes the next waiting job, so one long scene does not leave the other card unused.
            while True:
                try:
                    index, job = pending.get_nowait()
                except queue.Empty:
                    return
                started = time.monotonic()
                try:
                    result = worker_function(gpu_id, job)
                    with result_lock:
                        results.append((index, result, gpu_id, time.monotonic() - started))
                except Exception as error:
                    with result_lock:
                        failures.append((gpu_id, index, job, error, time.monotonic() - started))
                    # Keep executing the remaining independent jobs on this
                    # worker; every failure is reported below.

        threads = [
            threading.Thread(
                target=worker,
                args=(gpu_id,),
                name=f"h3-gpu-{gpu_id}",
                daemon=True,
            )
            for gpu_id in self.gpu_ids
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        if failures:
            messages = "\n".join(
                f"GPU {gpu}: job {job!r} failed after {duration:.1f}s: {error}"
                for gpu, _index, job, error, duration in failures
            )
            raise RuntimeError("GPU jobs failed:\n" + messages)

        results.sort(key=lambda item: item[0])
        return [result for _index, result, _gpu_id, _duration in results]

