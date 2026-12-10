# H200 runs (2026-12-06)

The runs used one cloud machine with an NVIDIA H200 and an Intel Xeon Platinum 8568Y+ CPU (AVX-512). The CPU runs
and the GPU runs' host side each used 20 threads.

Every run simulates 22 h with a 60 s time step (1,320 RK4 steps), with no random walk and no output. "full" is the
full STOFS-3D-Atlantic 3D mesh, "MAB" its Mid-Atlantic part (700k nodes, 49 levels). Particles are released over the
mesh, each at its own point, except in the `*_src_*` runs, which use 1,000 release points.

- `runs/` has one JSON record per run, with its settings, wall time, timings, code checksum and host. `C_` runs are
  on the CPU and `G_` runs on the GPU. `r1` to `r3` are timing repeats.
- `comparisons/` has the final particle state of each run compared with the CPU reference, property by property.
- `dumps_sha256_pod.txt` has the checksums of the state dumps, which are not included.

## Wall time (median of 3)
| Case | CPU | CPU + A7 | GPU | GPU + A7 | GPU + A7 + A8 | Speedup |
|---|---|---|---|---|---|---|
| full, 1M | 354.1 s | 246.9 s | 215.4 s | 109.9 s | 80.0 s | 3.1× |
| full, 10M | | 1449.7 s (1 run) | 348.4 s | 241.9 s | 214.9 s | 6.7× |
| MAB, 1M | | 147.5 s | | | 45.0 s | 3.3× |
| MAB, 4M | | 471.0 s | | | 87.2 s | 5.4× |

A7 is the parallel reader (`otgpu/fastread.py`) and A8 the regrid on the GPU (`device_regrid=True`). The speedup
compares the fastest CPU and GPU runs. The CPU runs use OceanTracker with the two fixes plus some CPU-only speedups
that are not in this repository; one of these changes a few `cell_search_status` and `z_fraction` values.

## Exactness
- The 10 GPU runs with state dumps (with and without A7 and A8, on both meshes) end in exactly the same particle
  state as the CPU reference. So does the CPU run with A7.
- `G_a8chk` and `C_a7chk` also compared every A7 read (166 and 56) and every A8 regrid (20) with OceanTracker's own
  reader as they ran. None differed.
- Unpatched OceanTracker 0.5.3.10 ends differently for about 9 % of particles, because of the tide bug fixed by
  patch 0001.
