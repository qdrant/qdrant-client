"""Fixed-size elementwise kernels for a local, optional Nytro C build."""

from nytro import MutSlice, Slice, f32, f64, i64, requires, verified


@verified(backend="c", strict_fp=True)
def absdiff(x: Slice[f32], q: Slice[f64], out: MutSlice[f64]) -> i64:
    requires(len(x) == 65536)
    requires(len(q) == 128)
    requires(len(out) == 65536)
    for i in range(len(out)):
        d: f64 = f64(x[i]) - q[i % 128]
        if d < 0.0:
            d = -d
        out[i] = d
    return len(out)


@verified(backend="c", strict_fp=True)
def sqdiff(x: Slice[f32], q: Slice[f64], out: MutSlice[f64]) -> i64:
    requires(len(x) == 65536)
    requires(len(q) == 128)
    requires(len(out) == 65536)
    for i in range(len(out)):
        d: f64 = f64(x[i]) - q[i % 128]
        out[i] = d * d
    return len(out)
