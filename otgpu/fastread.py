"""A7, a parallel reader for compressed SCHISM hindcasts. Gives the same values as the stock reader.

The stock reader decompresses one chunk at a time on one thread. This reads the compressed chunks directly,
decompresses them on a thread pool, and decodes the next time steps ahead. Unsupported files use the stock reader.
Call install(workers) before the run; check=True compares every read with the stock reader.
"""

import os
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_extra = os.path.join(_here, 'extra_pkgs')  # optional h5py and isal
if os.path.isdir(_extra) and _extra not in sys.path:
    sys.path.append(_extra)

try:
    if os.environ.get('OT_A7_INFLATE') == 'zlib':
        raise ImportError
    from isal.isal_zlib import decompress as _inflate

    INFLATE = 'isal'
except ImportError:
    _inflate = zlib.decompress
    INFLATE = 'zlib'

_pool = None
_workers = None
_stock_read = None
_meta = {}  # (file, inode, mtime, var) -> layout, or None to use the stock reader
_cache = {}  # (file, var, file offset) -> (_StepFuture, bytes, hindcast step)
_cache_bytes = [0]
_ds = {}  # prefetch state per dataset
_fallback_noted = set()
budget = int(os.environ.get('OT_A7_PREFETCH_MB', '4096')) * 2**20
ahead_steps = int(os.environ.get('OT_A7_AHEAD_STEPS', '4'))
ahead = os.environ.get('OT_A7_AHEAD', '1') == '1'
stats = dict(
    fast_calls=0, slow_calls=0, steps_decoded=0, steps_hit=0, steps_waited=0, chunks=0, inflate=INFLATE
)


def _state(self):
    s = _ds.get(id(self))
    if s is None:
        s = _ds[id(self)] = dict(seen={}, dir={}, last_call={}, vars=[], ncalls=0)
    return s


_kernel = None


def _get_kernel():
    global _kernel
    if _kernel is None:
        from numba import njit

        @njit(nogil=True, cache=False)
        def unshuffle4(src, out_u4, n_el, stride):
            # undo the HDF5 byte shuffle
            for i in range(n_el):
                out_u4[i] = (
                    np.uint32(src[i])
                    | (np.uint32(src[stride + i]) << 8)
                    | (np.uint32(src[2 * stride + i]) << 16)
                    | (np.uint32(src[3 * stride + i]) << 24)
                )

        @njit(nogil=True, cache=False)
        def unshuffle_bytes(src, out_u1, n_el, stride, isz):
            for b in range(isz):
                for i in range(n_el):
                    out_u1[i * isz + b] = src[b * stride + i]

        @njit(nogil=True, cache=False)
        def mask(out, fills):
            for i in range(out.size):
                x = out[i]
                for j in range(fills.size):
                    if x == fills[j]:
                        out[i] = np.nan
                        break

        def k(src, out, n_el, stride, shuffled, fills64):
            """Unshuffle one chunk into out, then set fill values to NaN as xarray does."""
            isz = out.dtype.itemsize
            need = (stride * isz) if shuffled else n_el * isz
            if src.size < need:
                raise RuntimeError(f'A7: inflated chunk has {src.size} bytes, expected at least {need}')
            if not shuffled:
                out.view(np.uint8)[:] = src[: n_el * isz]
            elif isz == 4:
                unshuffle4(src, out.view(np.uint32), n_el, stride)
            else:
                unshuffle_bytes(src, out.view(np.uint8), n_el, stride, isz)
            t = out.dtype.type
            fills = np.array([t(f) for f in fills64 if np.float64(t(f)) == f], out.dtype)
            if fills.size:
                mask(out, fills)

        _kernel = k
    return _kernel


def _note_fallback(var, why):
    if var not in _fallback_noted:
        _fallback_noted.add(var)
        stats.setdefault('fallbacks', {})[var] = why
        print(f'A7: "{var}" uses the stock reader ({why})', flush=True)


def _var_meta(fname, var):
    try:
        st = os.stat(fname)
    except OSError as e:
        _note_fallback(var, f'stat failed: {e}')
        return None
    key = (fname, st.st_ino, st.st_mtime_ns, var)  # a rewritten file gets a new key
    if key in _meta:
        return _meta[key]
    m, why = None, None
    try:
        import h5py
        import pandas as pd

        with h5py.File(fname, 'r') as f:
            d = f[var]
            pl = d.id.get_create_plist()
            filters = [pl.get_filter(i)[0] for i in range(pl.get_nfilters())]
            attrs = dict(d.attrs)
            ok = (
                d.dtype.kind == 'f'
                and d.dtype.itemsize in (4, 8)
                and d.ndim >= 2
                and d.chunks is not None
                and d.chunks[0] == 1
                and tuple(d.chunks[2:]) == tuple(d.shape[2:])
                and filters in ([1], [2, 1])
                and d.dtype.byteorder in ('=', '<', '|')
                and not any(k in attrs for k in ('scale_factor', 'add_offset', '_Unsigned'))
            )
            if not ok:
                why = f'layout not covered (dtype {d.dtype}, chunks {d.chunks}, filters {filters})'
            else:
                # same fill values as xarray
                fills = set()
                for k in ('missing_value', '_FillValue'):
                    if k in attrs:
                        fills |= {fv for fv in np.ravel(attrs[k]) if not pd.isnull(fv)}
                fills64 = np.array(sorted(float(np.float64(fv)) for fv in fills), np.float64)
                # workers read chunks with os.pread because HDF5 is not thread-safe
                chunks = {}
                for i in range(d.id.get_num_chunks()):
                    ci = d.id.get_chunk_info(i)
                    chunks[tuple(ci.chunk_offset[:2])] = (
                        int(ci.byte_offset),
                        int(ci.size),
                        int(ci.filter_mask),
                    )
                complete = all(
                    (t, lo) in chunks and chunks[(t, lo)][2] == 0
                    for t in range(d.shape[0])
                    for lo in range(0, d.shape[1], d.chunks[1])
                )
                if not complete:
                    why = 'unallocated chunks or chunks with skipped filters'
                elif not all(isinstance(fv, np.floating) for fv in fills):
                    why = 'non-float fill values'
                else:
                    m = dict(
                        shape=tuple(d.shape),
                        dtype=np.dtype(d.dtype).newbyteorder('='),
                        clen=int(d.chunks[1]),
                        shuffled=(filters == [2, 1]),
                        fills=fills64,
                        chunks=chunks,
                    )
    except Exception as e:
        why = f'{type(e).__name__}: {e}'
    if m is None:
        _note_fallback(var, why)
    _meta[key] = m
    return m


def _decode_chunk(fname, var, off, lo, m, flat):
    """Decode one chunk into its slice of flat (runs on a worker thread)."""
    shape = m['shape']
    inner = int(np.prod(shape[2:])) if len(shape) > 2 else 1
    n_nodes, clen = shape[1], m['clen']
    pos, size, _ = m['chunks'][(off, lo)]
    fd = os.open(fname, os.O_RDONLY)
    try:
        raw = os.pread(fd, size, pos)
    finally:
        os.close(fd)
    if len(raw) != size:
        raise RuntimeError(f'A7: short read of {var} chunk ({off}, {lo}) in {fname}')
    src = np.frombuffer(_inflate(raw), np.uint8)
    n = min(clen, n_nodes - lo) * inner
    _get_kernel()(src, flat[lo * inner : lo * inner + n], n, clen * inner, m['shuffled'], m['fills'])
    stats['chunks'] += 1


class _StepFuture:
    """One time step of one variable, decoded as one task per chunk."""

    def __init__(self, fname, var, off, m):
        self.out = np.empty(m['shape'][1:], m['dtype'])
        flat = self.out.reshape(-1)
        self.futs = [
            _pool.submit(_decode_chunk, fname, var, off, lo, m, flat)
            for lo in range(0, m['shape'][1], m['clen'])
        ]
        stats['steps_decoded'] += 1

    def done(self):
        return all(f.done() for f in self.futs)

    def cancel(self):
        for f in self.futs:
            f.cancel()

    def result(self):
        for f in self.futs:
            f.result()
        return self.out


def _submit(fname, var, off, m, step):
    key = (fname, var, int(off))
    if key not in _cache:
        nbytes = int(np.prod(m['shape'][1:])) * m['dtype'].itemsize
        _cache[key] = (_StepFuture(fname, var, int(off), m), nbytes, int(step))
        _cache_bytes[0] += nbytes
    return _cache[key][0]


def _locate(self, var, steps):
    """File name and offset of each step, or None if a step is outside the files."""
    vi = self.info['variables'].get(var)
    if vi is None:
        return None
    n = self.info['time_coord'].size
    if vi['time_step_to_fileID_map'].size != n:
        return None
    out = []
    for s in steps:
        s = int(s)
        if s < 0 or s >= n:
            return None
        out.append(
            (
                self.info['files'][vi['time_step_to_fileID_map'][s]]['name'],
                int(vi['time_step_to_file_offset_map'][s]),
            )
        )
    return out


def _drop(key, cancel=True):
    fu, nb, _ = _cache.pop(key)
    _cache_bytes[0] -= nb
    if cancel:
        fu.cancel()


def _prefetch(self, var, steps):
    """Start decoding the steps likely to be read next, within the memory budget."""
    S = _state(self)
    S['ncalls'] += 1
    S['last_call'][var] = S['ncalls']
    active = [v for v in S['vars'] if S['ncalls'] - S['last_call'].get(v, -(10**9)) <= 2 * len(S['vars'])]
    prev = S['seen'].get(var)
    S['seen'][var] = steps
    if prev is not None and len(prev) == len(steps):
        S['dir'][var] = int(np.sign(np.sum(steps - prev)))
    direction = S['dir'].get(var, 0)
    my_files = {f['name'] for f in self.info['files']}
    for key, (_, _, st) in list(_cache.items()):
        if key[0] not in my_files:
            continue
        if key[1] not in active:
            _drop(key)
        elif key[1] == var and direction and (st < steps.min() if direction > 0 else st > steps.max()):
            _drop(key)
    plans = [steps]
    if ahead and prev is not None and len(prev) == len(steps):
        delta = steps - prev  # assume the next requests keep this stride
        if np.any(delta != 0):
            plans += [steps + i * delta for i in range(1, ahead_steps + 1)]
    for st in plans:
        for v in active:
            loc = _locate(self, v, st)
            if loc is None:
                continue
            for (fname, off), s in zip(loc, st):
                m = _var_meta(fname, v)
                if m is None or (fname, v, off) in _cache:
                    continue
                if _cache_bytes[0] + int(np.prod(m['shape'][1:])) * m['dtype'].itemsize > budget:
                    return
                _submit(fname, v, off, m, s)


def _fast_read(self, file_var_name, nt):
    """Drop-in for OceanTrackerDataSet._read_time_varying_variable."""
    import xarray as xr

    info = self.info
    vi = info['variables'][file_var_name]
    time_dim = info['time_dim']
    if nt is None:
        nt = np.arange(vi['dims'][time_dim], dtype=np.int32)
    nt = np.asarray(nt)
    steps = nt[np.logical_and(nt >= 0, nt < info['time_coord'].size)].astype(np.int64)
    loc = _locate(self, file_var_name, steps) if steps.size else None
    ms = [_var_meta(f, file_var_name) for f, _ in loc] if loc else None
    if (
        not loc
        or any(m is None for m in ms)
        or any(
            m['shape'][1:] != ms[0]['shape'][1:]
            or m['dtype'] != ms[0]['dtype']
            or not np.array_equal(m['fills'], ms[0]['fills'])
            for m in ms
        )
        or vi.get('dims') is None
        or list(vi['dims'])[0] != time_dim
    ):
        stats['slow_calls'] += 1
        return _stock_read(self, file_var_name, nt)
    stats['fast_calls'] += 1
    S = _state(self)
    if file_var_name not in S['vars']:
        S['vars'].append(file_var_name)
    futs = [_submit(f, file_var_name, off, m, st) for (f, off), m, st in zip(loc, ms, steps)]
    _prefetch(self, file_var_name, steps)
    m0 = ms[0]
    parts = []
    for fu in futs:
        if fu.done():
            stats['steps_hit'] += 1
        else:
            stats['steps_waited'] += 1
        parts.append(fu.result())
    for key in {(f, file_var_name, off) for f, off in loc}:
        if key in _cache:
            _drop(key, cancel=False)
    if len(parts) == 1:
        data = parts[0][None]
    else:
        data = np.empty((len(parts),) + m0['shape'][1:], m0['dtype'])
        for i, p in enumerate(parts):
            data[i] = p
    dims = tuple(vi['dims'])
    return xr.DataArray(data, dims=dims, coords={time_dim: np.arange(len(parts))})


def _checked_read(self, file_var_name, nt):
    """Run both readers and stop at the first bit difference."""
    from time import perf_counter

    t0 = perf_counter()
    a = _fast_read(self, file_var_name, nt)
    t1 = perf_counter()
    b = _stock_read(self, file_var_name, nt)
    t2 = perf_counter()
    stats['t_fast'] = stats.get('t_fast', 0.0) + t1 - t0
    stats['t_stock'] = stats.get('t_stock', 0.0) + t2 - t1
    da, db = np.asarray(a.data), np.asarray(b.data)
    same = (
        da.dtype == db.dtype
        and da.shape == db.shape
        and tuple(a.dims) == tuple(b.dims)
        and np.array_equal(np.ascontiguousarray(da).view(np.uint8), np.ascontiguousarray(db).view(np.uint8))
    )
    stats['checked'] = stats.get('checked', 0) + 1
    stats['checked_values'] = stats.get('checked_values', 0) + int(db.size)
    if not same:
        raise RuntimeError(
            f'A7 check failed for {file_var_name} nt={nt}: {da.dtype}{da.shape}{a.dims} vs {db.dtype}{db.shape}{b.dims}'
        )
    return b


def _after_fork_in_child():
    """After a fork, start a new thread pool with an empty cache."""
    global _pool
    if _pool is not None:
        _pool = ThreadPoolExecutor(max_workers=_workers, thread_name_prefix='a7')
        _cache.clear()
        _cache_bytes[0] = 0
        _ds.clear()


def install(workers=None, check=False):
    """Replace OceanTracker's reader. Uses `workers` threads (default all cores)."""
    global _pool, _stock_read, _workers
    if _pool is not None:
        return True
    if int(np.__version__.split('.')[0]) < 2:
        print(
            f'A7 not installed: NumPy {np.__version__} < 2 (xarray masking compares differently)', flush=True
        )
        return False
    from oceantracker.reader import _oceantracker_dataset as D

    _workers = workers or len(os.sched_getaffinity(0))
    _pool = ThreadPoolExecutor(max_workers=_workers, thread_name_prefix='a7')
    os.register_at_fork(after_in_child=_after_fork_in_child)
    _get_kernel()(np.zeros(8, np.uint8), np.zeros(2, np.float32), 2, 2, True, np.zeros(1))  # compile now
    _stock_read = D.OceanTrackerDataSet._read_time_varying_variable
    D.OceanTrackerDataSet._read_time_varying_variable = _checked_read if check else _fast_read
    stats['workers'] = _workers
    return True
