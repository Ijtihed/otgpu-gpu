# otgpu

A GPU solver for [OceanTracker](https://github.com/oceantracker/oceantracker) 0.5.3.10. The particle time step runs
in CUDA, and the rest of OceanTracker runs as normal. The results match the CPU solver.

```python
ot.add_class('solver', class_name='otgpu.gpu_solver.GPUSolver',
             io_mode='lookahead_end', sync_timing=False, sort_interval=20, sort_mode='physical')
```

Needs CuPy and the CUDA toolkit (`nvcc`). Apply the two OceanTracker fixes in `patches/` with `git apply` to get
the same results as the fixed CPU solver.

Two options speed up reading the hydro files:
- the parallel reader, `otgpu.fastread.install()` before the run (needs `h5py`, and `isal` if available);
- the regrid on the GPU, `device_regrid=True` (needs patch 0001 and `OT_FIX_REGRID_TIDE=1`).

- `otgpu/gpu_solver.py`: the solver
- `otgpu/kernels.cu`: the CUDA kernels
- `otgpu/fastread.py`: the parallel reader
- `results/`: benchmark runs on an H200

## Results
Full STOFS-3D-Atlantic mesh, 22 h simulation, fastest settings on each side:

| Particles | CPU (20 threads) | GPU (H200) | Speedup |
|---|---|---|---|
| 1M | 246.9 s | 80.0 s | 3.1× |
| 10M | 1449.7 s | 214.9 s | 6.7× |

## Licence
MIT, see `LICENSE`. Parts are derived from OceanTracker, which is also MIT licensed.
