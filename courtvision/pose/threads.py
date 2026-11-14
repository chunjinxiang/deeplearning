"""The CPU thread count the scorers were frozen and tested with, applied wherever a frozen fit scores.

The frozen fingerprints hash SPL distances rounded to 4 decimals, and the distances depend on how many threads numpy's BLAS, OpenMP and torch use
(the order of floating-point sums). The freeze and the final tests ran with every pool at the project PC's default, its 14 logical CPUs.
Importing Ultralytics first sets OMP_NUM_THREADS=1 before those pools start, so every pool runs one thread: V1 upper's distances then moved by
up to 2.7e-5, its scores by up to 6e-5 points, and four fingerprints failed (13 Nov). ``freeze_threads`` sets every pool to the freeze value
for the duration and restores what was there before, so frozen scoring gives the freeze's numbers whatever was imported first.
"""
import contextlib
import functools

FREEZE_THREADS = 14            # the project PC's default at the freeze (os.cpu_count() there), in every BLAS, OpenMP and torch pool


@contextlib.contextmanager
def freeze_threads(threads=FREEZE_THREADS):
    """Every native thread pool (threadpoolctl) and torch's intra-op pool at ``threads`` inside the block; the previous counts afterwards."""
    import threadpoolctl
    import torch
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with threadpoolctl.threadpool_limits(limits=threads):
            yield
    finally:
        torch.set_num_threads(previous)


def pinned(score):
    """``score`` run inside ``freeze_threads``."""
    @functools.wraps(score)
    def run(*args, **kwargs):
        with freeze_threads():
            return score(*args, **kwargs)
    run.freeze_threads = True
    return run


def pin(fit):
    """The fit with its ``score`` run at the freeze's thread count (an instance attribute: the class and the saved file are untouched)."""
    if not getattr(fit.score, "freeze_threads", False):
        fit.score = pinned(fit.score)
    return fit
