"""GPU solver for OceanTracker. The particle time step runs in CUDA, everything else on the host.

Particles stay on the GPU. On steps with a release or output they are copied to the host, OceanTracker's own
code runs, and they are copied back. Based on OceanTracker's Solver (MIT licence, see LICENSE).
"""

import os, inspect, shutil, subprocess, hashlib
from datetime import datetime
from time import perf_counter
import numpy as np
import cupy as cp
from oceantracker.solver.solver import Solver
from oceantracker.shared_info import shared_info as si
from oceantracker.util.parameter_checking import ParamValueChecker as PVC
from oceantracker.util import time_util

if os.environ.get('OTGPU_NO_POOL') == '1':
    cp.cuda.set_allocator(None)

HERE = os.path.dirname(os.path.abspath(__file__))
_MODULES = {}


def get_module(fmad=False, prec=0, half=False):
    """Compile kernels.cu with nvcc and cache the cubin."""
    arch = os.environ.get('OTGPU_ARCH') or 'sm_' + str(cp.cuda.Device().compute_capability)
    key = (bool(fmad), int(prec), bool(half), arch)
    if key in _MODULES:
        return _MODULES[key]
    src = os.path.join(HERE, 'kernels.cu')
    cuda = os.environ.get('CUDA_PATH') or os.environ.get('CUDA_HOME')
    nvcc = os.path.join(cuda, 'bin', 'nvcc') if cuda else shutil.which('nvcc')
    if not nvcc or not os.path.exists(nvcc):
        raise RuntimeError('GPUSolver: nvcc not found (set CUDA_PATH or put nvcc on PATH)')
    h = hashlib.md5(open(src, 'rb').read() + subprocess.check_output([nvcc, '--version'])).hexdigest()[:10]
    cache = os.environ.get('OTGPU_CACHE_DIR') or os.path.join(HERE, 'build')
    cubin = os.path.join(cache, f'kernels_{h}_{arch}_fmad{int(fmad)}_prec{int(prec)}_half{int(half)}.cubin')
    if not os.path.exists(cubin):
        os.makedirs(cache, exist_ok=True)
        tmp = f'{cubin}.{os.getpid()}.tmp'
        cmd = [
            nvcc,
            '-cubin',
            f'-arch={arch}',
            '-O3',
            '-std=c++17',
            f'--fmad={"true" if fmad else "false"}',
            f'-DPREC={int(prec)}',
        ]
        if half:
            cmd.append('-DFIELD_HALF')
        subprocess.check_call(cmd + ['-o', tmp, src])
        os.replace(tmp, cubin)  # atomic, so parallel runs never load a partial file
    _MODULES[key] = cp.RawModule(path=cubin)
    return _MODULES[key]


TW_DTYPE = np.dtype([('b0', np.int32), ('b1', np.int32), ('w0', np.float64), ('w1', np.float64)], align=True)


def tw_of(reader, t):
    """Buffer slots and time weights for time t, and the (slot, hydro step) pairs used."""
    step, b, w = reader._time_step_and_buffer_offsets(t)
    tw = np.zeros((), dtype=TW_DTYPE)
    tw['b0'], tw['b1'], tw['w0'], tw['w1'] = int(b[0]), int(b[1]), float(w[0]), float(w[1])
    md = int(si.run_info.model_direction)
    return tw, [(int(b[k]), int(step) + k * md) for k in range(2) if w[k] != 0]


def hilbert_rank(x, y, order=16):
    """Rank of each point along a 2D Hilbert curve (used as an alternative cell sort key)."""
    n = 1 << order
    xi = ((x - x.min()) / max(np.ptp(x), 1e-30) * (n - 1)).astype(np.int64)
    yi = ((y - y.min()) / max(np.ptp(y), 1e-30) * (n - 1)).astype(np.int64)
    d = np.zeros_like(xi)
    s = n >> 1
    while s > 0:
        rx = ((xi & s) > 0).astype(np.int64)
        ry = ((yi & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        m = ry == 0
        flip = m & (rx == 1)
        xi = np.where(flip, s - 1 - xi, xi)
        yi = np.where(flip, s - 1 - yi, yi)
        xi, yi = np.where(m, yi, xi), np.where(m, xi, yi)
        s >>= 1
    rank = np.empty(d.size, np.int32)
    rank[np.argsort(d, kind='stable')] = np.arange(d.size, dtype=np.int32)
    return rank


class GPUSolver(Solver):

    SUPPORTED_READERS = ('SCHISMreader', 'SCHISMreaderV5')
    DEVICE_FIELD_PROPS = ('water_depth', 'tide', 'water_velocity', 'friction_velocity', 'degrees_per_meter')

    # Particle arrays, in the member order of struct Part in kernels.cu.
    PROPS = [
        'x',
        'x_last_good',
        'n_cell',
        'n_cell_last_good',
        'bc_coords',
        'bc_coords_last_good',
        'status',
        'status_last_good',
        'cell_search_status',
        'nz_cell',
        'z_fraction',
        'z_fraction_water_velocity',
        'water_velocity',
        'velocity_modifier',
        'v_temp',
        'tide',
        'water_depth',
        'friction_velocity',
        'degrees_per_meter',
        'age',
        'time_released',
    ]
    DEVICE_ONLY = ['moving', 'alive', 'counters']

    # Values hard-coded in kernels.cu; _check_layout stops the run if OceanTracker's differ.
    KERNEL_FLAGS = dict(
        particle_status_flags=dict(
            dead=-5, outside_open_boundary=-1, stationary=0, stranded_by_tide=3, on_bottom=6, moving=10
        ),
        cell_search_status_flags=dict(
            ok=0, hit_domain_boundary=-1, hit_open_boundary=-2, hit_dry_cell=-3, bad_coord=-20, failed=-30
        ),
        edge_types=dict(open_boundary=-2),
    )
    GRID_DTYPES = dict(dry_cell_index=np.uint8, is_dry_cell_buffer=np.int8)
    PART_DTYPES = dict(
        x=np.float64,
        x_last_good=np.float64,
        n_cell=np.int32,
        n_cell_last_good=np.int32,
        bc_coords=np.float32,
        bc_coords_last_good=np.float32,
        status=np.int8,
        status_last_good=np.int8,
        cell_search_status=np.int8,
        nz_cell=np.int32,
        z_fraction=np.float32,
        z_fraction_water_velocity=np.float32,
        water_velocity=np.float64,
        velocity_modifier=np.float64,
        v_temp=np.float64,
        tide=np.float64,
        water_depth=np.float64,
        friction_velocity=np.float64,
        degrees_per_meter=np.float64,
        age=np.float64,
        time_released=np.float64,
        moving=np.uint8,
        alive=np.uint8,
        counters=np.uint64,
    )

    KERNELS = [
        'k_rk4_fused',
        'k_bookkeep_locate',
        'k_dry_index',
        'k_stranding',
        'k_status_counts',
        'k_begin_step',
        'k_walk',
        'k_fix',
        'k_vertical',
        'k_set_alive',
        'k_interp_vel',
        'k_rk_update',
        'k_update_props',
        'k_sort_keys',
        'k_resuspend',
    ]

    def __init__(self):
        super().__init__()
        self.add_default_params(
            gpu_mode=PVC(
                'fused',
                str,
                possible_values=['fused', 'unfused'],
                doc_str='fused: one kernel per RK4 step; unfused: one kernel per pass, as the CPU code is organised',
            ),
            sort_interval=PVC(0, int, min=0, doc_str='steps between sorts of particles by cell, 0 = never'),
            sort_key=PVC('cell', str, possible_values=['cell', 'hilbert']),
            sort_mode=PVC(
                'perm',
                str,
                possible_values=['perm', 'physical'],
                doc_str='perm: process in sorted order through an index; physical: reorder the particle arrays',
            ),
            bookkeeping_locates=PVC(
                2, int, possible_values=[1, 2], doc_str='2 = as OceanTracker; 1 = faster, not equivalent'
            ),
            fmad=PVC(
                False, bool, doc_str='allow fused multiply-add (False keeps results bitwise comparable)'
            ),
            prec=PVC(
                0,
                int,
                possible_values=[0, 1, 2],
                doc_str='0: exact fp64; 1: fp64 positions, fp32 cell-local arithmetic (approximate); '
                '2: positions rounded to fp32 (inaccurate by design, for demonstration)',
            ),
            sync_timing=PVC(True, bool, doc_str='synchronise after each phase for the timing breakdown'),
            block_size=PVC(128, int),
            seed=PVC(
                None,
                int,
                doc_str='random-walk seed; default 12345 if use_random_seed, else random (stored in info)',
            ),
            perturb_x0=PVC(
                0.0,
                float,
                min=0.0,
                doc_str='sensitivity studies: shift initial positions by this distance (m)',
            ),
            field_half=PVC(
                False, bool, doc_str='store velocity as fp16 on the device (accuracy not validated)'
            ),
            resuspension_test_draw=PVC(
                -1.0,
                float,
                doc_str='test only: >= 0 replaces the |N(0,1)| resuspension draw by this constant',
            ),
            io_mode=PVC(
                'sync',
                str,
                possible_values=['sync', 'lookahead', 'lookahead_end'],
                doc_str='sync: stock reader every step; lookahead/lookahead_end: read the next hydro step on the '
                'host while the GPU works (needs time_buffer_size >= 3 and sync_timing=False)',
            ),
            device_regrid=PVC(
                False,
                bool,
                doc_str='A8: in lookahead reads, zero the bottom velocity and regrid it to sigma levels on '
                'the GPU (k_regrid_vel) instead of on the host; falls back to the host when the '
                'setup is not covered (see info["device_regrid"])',
            ),
        )

    def _check_supported(self):
        fgm = si.core_class_roles.field_group_manager
        r = fgm.reader
        msg = []
        if len(si.class_roles.velocity_modifiers) > 0:
            msg.append('velocity modifiers')
        if len(si.class_roles.trajectory_modifiers) > 0:
            msg.append('trajectory modifiers')
        if si.settings.backtracking:
            msg.append('backtracking')
        if si.settings.use_resuspension and si.run_info.is3D_run:
            rs = si.core_class_roles.resuspension
            if type(rs).__name__ != 'Resuspension':
                msg.append(f'resuspension class {type(rs).__name__} (device implements Resuspension only)')
            if 'friction_velocity' not in r.fields:
                msg.append('resuspension without a friction_velocity field')
        if r.info['is3D'] and r.info['vert_grid_type'] != si.vertical_grid_types.Sigma:
            msg.append('non-sigma vertical grid')
        if si.settings.use_dispersion and si.run_info.is3D_run and si.settings.use_A_Z_profile:
            msg.append('A_Z profile')
        if hasattr(fgm, 'fgm_hydro_grids'):
            msg.append('nested grids')
        if self.params['RK_order'] != 4:
            msg.append(f'RK_order={self.params["RK_order"]} (device integrator is RK4 only)')
        if type(r).__name__ not in self.SUPPORTED_READERS:
            msg.append(f'reader {type(r).__name__} (validated: {", ".join(self.SUPPORTED_READERS)})')
        if type(fgm.interpolator).__name__ != 'InterpTriangularGrid':
            msg.append(f'interpolator {type(fgm.interpolator).__name__}')
        ma = np.asarray(
            si.core_class_roles.particle_group_manager.info.get('max_age_for_each_release_group', []),
            dtype=np.float64,
        )
        if np.any(ma < abs(si.run_info.duration) + abs(si.settings.time_step)):
            msg.append(
                'release-group max_age shorter than the run (age-based culling is not done on the device)'
            )
        from oceantracker.particle_properties._base_particle_properties import (
            FieldParticleProperty,
            CustomParticleProperty,
        )

        extra = [
            k
            for k, i in si.class_roles.particle_properties.items()
            if (isinstance(i, FieldParticleProperty) and k not in self.DEVICE_FIELD_PROPS)
            or isinstance(i, CustomParticleProperty)
        ]
        if extra:
            msg.append('particle properties not updated on the device: ' + ', '.join(extra))
        if len(getattr(si.class_roles, 'event_loggers', {}) or {}) > 0:
            msg.append('event loggers')
        if si.core_class_roles.integrated_model is not None:
            msg.append('integrated model')
        if (
            si.settings.restart_interval is not None
            or si.settings.continuable
            or si.run_info.restarting
            or si.run_info.continuing
        ):
            msg.append('restart/continuation')
        if si.settings.use_dispersion and type(si.core_class_roles.dispersion).__name__ != 'RandomWalk':
            msg.append(f'dispersion class {type(si.core_class_roles.dispersion).__name__}')
        if r.fields['water_depth'].is_time_varying():
            msg.append('time-varying water depth')
        if self.params['io_mode'] != 'sync':
            if si.settings.time_buffer_size < 3:
                msg.append(f'io_mode={self.params["io_mode"]} with time_buffer_size < 3')
            if self.params['sync_timing']:
                msg.append(f'io_mode={self.params["io_mode"]} with sync_timing=True')
        if msg:
            raise NotImplementedError('GPUSolver does not support: ' + ', '.join(msg))

    def _check_layout(self):
        """The kernels assume OceanTracker's flag values and array dtypes; stop if any differ."""
        r = si.core_class_roles.field_group_manager.reader
        bad = []
        for group, flags in self.KERNEL_FLAGS.items():
            for k, v in flags.items():
                if int(getattr(si, group)[k]) != v:
                    bad.append(f'{group}.{k}={getattr(si, group)[k]} (kernel {v})')
        for k, v in si.particle_status_flags.items():
            if not -16 <= int(v) <= 15:
                bad.append(f'particle_status_flags.{k}={v} (histogram range -16..15)')
        for k, dt in self.GRID_DTYPES.items():
            if r.grid[k].dtype != dt:
                bad.append(f'grid {k} dtype {r.grid[k].dtype} (kernel {np.dtype(dt)})')
        ncv = r.fields['water_velocity'].data.shape[3]
        if ncv != (3 if r.info['is3D'] else 2):
            bad.append(f'water_velocity has {ncv} components')
        for k in ('water_velocity', 'tide', 'water_depth'):
            if r.fields[k].data.dtype != np.float32:
                bad.append(f'field {k} dtype {r.fields[k].data.dtype}')
        pp = si.class_roles.particle_properties
        for k, dt in self.PART_DTYPES.items():
            if k in pp and pp[k].data.dtype != dt:
                bad.append(f'particle property {k} dtype {pp[k].data.dtype} (kernel {np.dtype(dt)})')
        if bad:
            raise RuntimeError(
                'GPUSolver: OceanTracker data layout differs from the kernels: ' + '; '.join(bad)
            )

    def solve(self):
        """Same loop as Solver.solve, with the time step on the GPU."""
        self._check_supported()
        ri = si.run_info
        pgm, fgm = si.core_class_roles.particle_group_manager, si.core_class_roles.field_group_manager
        lookahead = self.params['io_mode'] != 'sync'
        ri.time_steps_completed = 0
        computation_started = datetime.now()
        model_times = ri.times

        # first step on the host, exactly as the CPU solver
        t0 = perf_counter()
        fgm.update_readers(model_times[0])
        si.block_timer('Reading hindcast', t0)
        nt2, t2 = 0, model_times[0]
        new = pgm.release_particles(nt2, t2)
        self._pre_step_bookkeeping(nt2, t2, new)
        pgm.status_counts_and_kill_old_particles(t2)
        self._setup_gpu()
        if lookahead:
            self._init_lookahead()

        dt = si.settings.time_step * ri.model_direction
        nt_screen = max(1, int(si.settings.screen_output_time_interval / si.settings.time_step))
        t_loop = perf_counter()
        for nt1 in range(0, model_times.size - 1):
            t1 = model_times[nt1]
            self.info['time_sec'] = t1
            if lookahead:
                m, new_interval = self._fields_lookahead(t1, dt)
            else:
                self._fields_sync(t1)

            self._maybe_sort(nt1)
            self._rk_step(t1, dt, nt1)

            nt2, t2 = nt1 + 1, model_times[nt1 + 1]
            self._release_or_bookkeeping(nt2, t2)
            ri.time_steps_completed += 1

            if lookahead:
                self._prefetch(m, new_interval, nt2, t2, is_last=nt2 == model_times.size - 1, dt=dt)
            elif nt2 % nt_screen == 0 or nt2 == model_times.size - 1:
                self._screen_output(nt2, t2)
            if abs(t2 - ri.start_time) > ri.duration:
                break
        cp.cuda.runtime.deviceSynchronize()
        si.block_timer('GPU time stepping loop', t_loop)

        self._finish_info()
        fgm.reader.grid['dry_cell_index'][:] = self.dev['dry_index'].get()
        self._download_particles()
        self._free_device()
        pgm.status_counts_and_kill_old_particles(t2)
        ri.end_time = t2
        ri.model_end_date = t2.astype('datetime64[s]')
        ri.model_run_duration = ri.end_time - ri.start_time
        ri.computation_started = computation_started
        ri.computation_ended = datetime.now()
        ri.computation_duration = datetime.now() - computation_started

    def _release_or_bookkeeping(self, nt2, t2):
        """End of a step. Runs on the host if a release or output is due, otherwise on the GPU."""
        pgm = si.core_class_roles.particle_group_manager
        g_host = si.core_class_roles.field_group_manager.reader.grid
        output_due = self._output_due(nt2)
        t0 = perf_counter()
        if output_due or self._release_due(nt2):
            g_host['dry_cell_index'][:] = self.dev['dry_index'].get()  # so the host sees the GPU's dry cells
        new = pgm.release_particles(nt2, t2)
        si.block_timer('Releasing particles', t0)
        if new.size > 0 or output_due:
            t0 = perf_counter()
            self._download_particles()
            self._pre_step_bookkeeping(nt2, t2, new)
            self._host_end_of_step(t2)
            self._upload_particles()
            self.dev['dry_index'].set(g_host['dry_cell_index'])
            si.block_timer('GPU host step (bookkeeping, statistics, tracks)', t0)
            self.info['host_steps'] = self.info.get('host_steps', 0) + 1
        else:
            self._bookkeeping(nt2, t2)
            if self._removal_due():
                self._download_particles()
                self._host_end_of_step(t2)
                self._upload_particles()

    def _host_end_of_step(self, t2):
        """Remove dead particles if due, then count statuses."""
        pgm = si.core_class_roles.particle_group_manager
        pgm.remove_dead_particles_from_memory()
        pgm.status_counts_and_kill_old_particles(t2)

    def _removal_due(self):
        """Same condition as OceanTracker's dead-particle removal."""
        n_dead = si.run_info.particle_counts['current_status_counts']['dead']
        return n_dead > si.settings.min_dead_to_remove and n_dead >= 0.25 * si.run_info.particles_in_buffer

    def _release_due(self, nt):
        return any(
            bool(rg.schedulers['release'].do_task(nt))
            for rg in si.class_roles.release_groups.values()
            if nt < rg.schedulers['release'].task_flag.size
        )

    def _output_due(self, nt):
        """True if statistics or tracks are written at step nt."""
        due = lambda s: nt < s.task_flag.size and bool(s.do_task(nt))
        for i in si.class_roles.particle_statistics.values():
            if i.params['write'] and due(i.schedulers['count_scheduler']):
                return True
        return bool(
            si.settings.write_tracks and due(si.core_class_roles.tracks_writer.schedulers['write_scheduler'])
        )

    def _screen_output(self, nt2, t2):
        c = self._counts()
        si.msg_logger.msg(
            f'GPU {nt2:05d} {time_util.seconds_to_isostr(t2)} '
            + ' '.join(f'{k}:{v}' for k, v in c.items() if v)
        )

    def _finish_info(self):
        info, ml = self.info, si.msg_logger
        cnt = self.pdev['counters'].get() + getattr(self, '_cnt_acc', 0)
        info['gpu_counters'] = dict(walk_steps=int(cnt[0]), failed_walks=int(cnt[1]), bad_z=int(cnt[2]))
        if cnt[1] > 0:
            # failed walks are moved back, which matches 0.5.3.10
            info['equivalence_warning'] = f'{int(cnt[1])} triangle walks exceeded max_search_steps'
            ml.msg(
                f'GPUSolver: {int(cnt[1])} triangle walks exceeded max_search_steps='
                f'{si.core_class_roles.field_group_manager.interpolator.params["max_search_steps"]}. '
                'The device moves these particles back without the CPU KD-tree retry; this matches OceanTracker 0.5.3.10 '
                '(whose retry result is discarded) but not a version where that retry takes effect.',
                warning=True,
                hint='increase interpolator max_search_steps or decrease time_step',
            )
        info['gpu_mem_used_bytes'] = int(cp.get_default_memory_pool().used_bytes())
        info['gpu_params'] = {
            k: self.params[k]
            for k in [
                'gpu_mode',
                'sort_interval',
                'sort_key',
                'sort_mode',
                'bookkeeping_locates',
                'fmad',
                'prec',
                'field_half',
                'io_mode',
            ]
        }
        if info.get('stale_slot_reads'):
            ml.msg(
                f'GPUSolver: {info["stale_slot_reads"]} field interpolations used a ring-buffer slot holding an older '
                'hydro step, as the CPU reader does when the time step does not divide the hydro interval '
                '(see patches/0002).',
                warning=True,
                hint='use a time step that divides the hydro-model output interval',
            )

    def _free_device(self):
        """Free all GPU memory."""
        self.dev = self.pdev = None
        self.grid_struct = self.part_struct = self.perm = self.slot_of = self.status_counts = None
        if hasattr(self, '_rw_dev'):
            del self._rw_dev
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        self.info['gpu_mem_after_free_bytes'] = int(pool.used_bytes())

    def _t(self, name, t0):
        if self.params['sync_timing']:
            cp.cuda.runtime.deviceSynchronize()
        si.block_timer(name, t0)

    def _setup_gpu(self):
        """Upload the grid, hydro fields and particles."""
        t0 = perf_counter()
        fgm = si.core_class_roles.field_group_manager
        r = fgm.reader
        g, F = r.grid, r.fields
        self._check_layout()
        self._seed = self._resolve_seed()
        self.mod = get_module(self.params['fmad'], self.params['prec'], self.params['field_half'])
        self.kern = {n: self.mod.get_function(n) for n in self.KERNELS}
        self.is3d = bool(r.info['is3D'])
        self.geographic = bool(si.settings.use_geographic_coords)
        self.has_fric = 'friction_velocity' in F
        rs = si.core_class_roles.resuspension if (si.settings.use_resuspension and self.is3d) else None
        self.resuspension = (
            None
            if rs is None
            else (float(rs.info['resuspension_factor']), float(rs.params['critical_friction_velocity']))
        )

        d = self.dev = {}
        d['tri'] = cp.asarray(g['triangles'], dtype=cp.int32)
        d['adj'] = cp.asarray(g['adjacency'], dtype=cp.int32)
        if self.params['prec'] == 0:
            d['bct'] = cp.asarray(np.ascontiguousarray(g['bc_transform'], dtype=np.float64))
        else:  # mixed precision
            d['bct32'] = cp.asarray(
                np.ascontiguousarray(g['bc_transform'][:, :2, :].reshape(-1, 4), dtype=np.float32)
            )
            d['rn'] = cp.asarray(np.ascontiguousarray(g['bc_transform'][:, 2, :], dtype=np.float64))
        d['dry_index'] = cp.asarray(g['dry_cell_index'])
        d['dry_buf'] = cp.asarray(g['is_dry_cell_buffer'])
        vel = F['water_velocity'].data
        d['vel'] = cp.empty(vel.shape, dtype=cp.float16 if self.params['field_half'] else cp.float32)
        d['tide'] = cp.empty(F['tide'].data.shape[:2], dtype=cp.float32)
        d['wdepth'] = cp.asarray(np.ascontiguousarray(F['water_depth'].data[0, :, 0, 0]))
        if self.has_fric:
            d['fric'] = cp.empty(F['friction_velocity'].data.shape[:2], dtype=cp.float32)
        if self.geographic:
            d['dpm'] = cp.asarray(np.ascontiguousarray(F['degrees_per_meter'].data[0, :, 0, :]))
        sigma_map_dz = 0.0
        if self.is3d:
            d['sigma'] = cp.asarray(g['sigma_interface'].astype(np.float64))
            d['sigma_nz_map'] = cp.asarray(g['sigma_nz_map'].astype(np.int64))
            sigma_map_dz = float(g['sigma_map_z'][1] - g['sigma_map_z'][0])

        # packed in the member order of struct Grid in kernels.cu
        ptr = lambda name: d[name].data.ptr if name in d else 0
        ip = fgm.interpolator.params
        ints = [
            ptr(n)
            for n in [
                'tri',
                'adj',
                'bct',
                'dry_index',
                'dry_buf',
                'vel',
                'tide',
                'wdepth',
                'fric',
                'dpm',
                'sigma',
                'sigma_nz_map',
                'bct32',
                'rn',
            ]
        ]
        ints += [
            g['x'].shape[0],
            g['triangles'].shape[0],
            vel.shape[2],
            vel.shape[3],
            vel.shape[0],
            ip['max_search_steps'],
            int(si.settings.block_dry_cells),
            int(bool(fgm.info.get('use_open_boundary', False))),
            int(self.is3d),
            int(self.geographic),
            int(self.has_fric),
            si.run_info.vector_components,
        ]
        dbl = np.array(
            [ip['bc_walk_tol'], sigma_map_dz, si.settings.minimum_total_water_depth, si.settings.z0],
            np.float64,
        )
        self.grid_struct = cp.asarray(np.concatenate([np.array(ints, np.int64), dbl.view(np.int64)]))

        if self.params['sort_interval'] > 0:
            if self.params['sort_key'] == 'cell':
                rank = np.arange(g['triangles'].shape[0], dtype=np.int32)
            else:
                xy = g['x'][g['triangles']].mean(axis=1)
                rank = hilbert_rank(xy[:, 0], xy[:, 1])
            d['cell_rank'] = cp.asarray(rank)

        self.slot_step = np.full(
            g['nt_hindcast'].shape, -999, np.int64
        )  # hydro step held by each device slot
        self._setup_device_regrid()
        self._fields_sync_slots(force=True)
        self._t('GPU setup grid+fields', t0)
        self._upload_particles()

    def _setup_device_regrid(self):
        """Regrid velocity on the GPU (A8) if this setup allows it."""
        self._vel_dev = {}  # ring slot -> hydro step regridded on the GPU
        self.dregrid = False
        if not self.params['device_regrid']:
            self.info['device_regrid'] = 'off'
            return
        r = si.core_class_roles.field_group_manager.reader
        g, F = r.grid, r.fields
        why = []
        if not self.is3d:
            why.append('2D')
        if not r.params.get('regrid_z_to_sigma_levels'):
            why.append('no regrid to sigma')
        if os.environ.get('OT_FIX_REGRID_TIDE') != '1':
            why.append('needs OT_FIX_REGRID_TIDE=1 (regrid with the step\'s own tide)')
        if self.params['field_half']:
            why.append('field_half')
        if self.params['fmad']:
            why.append('fmad=True (fused multiply-add would change the regridded values)')
        if self.params['io_mode'] == 'sync':
            why.append('io_mode sync')
        fvi = [(k, v) for k, v in F['water_velocity'].info['file_vars_info'].items() if k is not None]
        if len(fvi) > 3 or any(v['vector_components_per_file_var'] != 1 for _, v in fvi):
            why.append('velocity file variables are not one component each')
        zif, sig, bidx = (
            g.get('z_interface_fractions'),
            g.get('sigma_interface'),
            g.get('bottom_interface_index'),
        )
        if zif is None or zif.ndim != 2 or zif.dtype != np.float32:
            why.append('z_interface_fractions not a float32 (node, level) array')
        if sig is None or sig.dtype != np.float64:
            why.append('sigma_interface not float64 (k_regrid_vel follows the float64 sigma arithmetic)')
        if bidx is None or bidx.dtype.kind not in 'iu':
            why.append('bottom_interface_index not integer')
        vel = F['water_velocity'].data
        if not why:
            if vel.shape[2] != sig.size:
                why.append('velocity levels != sigma levels')
            if int(bidx.max()) >= sig.size or int(bidx.max()) > zif.shape[1] - 2 or int(bidx.min()) < 0:
                why.append('bottom index outside the sigma levels')
        if why:
            self.info['device_regrid'] = 'off: ' + '; '.join(why)
            return
        d = self.dev
        d['rg_zif'] = cp.asarray(np.ascontiguousarray(zif))
        d['rg_bidx'] = cp.asarray(np.ascontiguousarray(bidx, dtype=np.int32))
        d['rg_sigma'] = cp.asarray(np.ascontiguousarray(sig))
        self._rg = dict(
            nzd=int(zif.shape[1]),
            nsig=int(sig.size),
            ncomp=int(vel.shape[3]),
            ragged=int(
                r.info['vert_grid_type'] in [si.vertical_grid_types.LSC, si.vertical_grid_types.Zfixed]
            ),
            kern=self.mod.get_function('k_regrid_vel'),
            vars=fvi,
        )
        self.dregrid = True
        self.info['device_regrid'] = 'on'

    def _velocity_on_device(self, r, s, nt_available):
        """Read one step of velocity, regrid it on the GPU, and copy it back to the host buffer."""
        t0 = perf_counter()
        d, rg = self.dev, self._rg
        raws = [
            r.read_file_var_as_4D_nodal_values(var_name, var_info, nt=nt_available)
            for var_name, var_info in rg['vars']
        ]
        si.block_timer('A8a read+decode wait', t0)
        t0 = perf_counter()
        comps = [cp.asarray(np.ascontiguousarray(x[0, :, :, 0], dtype=np.float32)) for x in raws]
        tide = cp.asarray(np.ascontiguousarray(r.fields['tide'].data[s, :, 0, 0]))
        cp.cuda.get_current_stream().synchronize()
        si.block_timer('A8b H2D raw components', t0)
        t0 = perf_counter()
        for c in comps:
            if c.shape != (d['rg_zif'].shape[0], rg['nzd']):
                raise RuntimeError(
                    f'GPUSolver device_regrid: velocity data shape {c.shape} vs grid {d["rg_zif"].shape}'
                )
        ptrs = [comps[m] if m < len(comps) else np.uint64(0) for m in range(3)]
        out = d['vel'][s]
        N = out.shape[0]
        bs = 128
        rg['kern'](
            ((N + bs - 1) // bs,),
            (bs,),
            (
                ptrs[0],
                ptrs[1],
                ptrs[2],
                np.int32(rg['ncomp']),
                np.int64(N),
                np.int32(rg['nzd']),
                d['rg_zif'],
                d['rg_bidx'],
                d['rg_sigma'],
                np.int32(rg['nsig']),
                d['wdepth'],
                tide,
                np.float64(si.settings.z0),
                np.float64(si.settings.minimum_total_water_depth),
                np.int32(rg['ragged']),
                out,
            ),
        )
        cp.cuda.get_current_stream().synchronize()
        si.block_timer('A8c regrid kernel (incl. queued GPU steps)', t0)
        t0 = perf_counter()
        host = r.fields['water_velocity'].data[s]
        if os.environ.get('OT_A8_CHECK') == '1':  # compare with the CPU regrid
            res = out.get()
            r.update_water_velocity_field(np.array([s]), nt_available)
            ref = r.fields['water_velocity'].data[s]
            diff = res.view(np.uint32) != ref.view(np.uint32)
            nd = int(np.count_nonzero(diff))
            n_val = int(np.count_nonzero(diff & ~(np.isnan(res) & np.isnan(ref))))
            self.info['a8_checked_steps'] = self.info.get('a8_checked_steps', 0) + 1
            if nd:
                print(f'A8 check: {nd} bit differences, {n_val} of them not NaN-vs-NaN', flush=True)
                bad = np.argwhere(res.view(np.uint32) != ref.view(np.uint32))[:5]
                raise RuntimeError(
                    f'A8 check failed at hydro step {nt_available[0]}: {nd} values differ, first '
                    f'{[(tuple(int(x) for x in b), hex(int(res.view(np.uint32)[tuple(b)])), hex(int(ref.view(np.uint32)[tuple(b)]))) for b in bad]}'
                )
            host[...] = res
        elif host.flags.c_contiguous:
            out.get(out=host)
        else:
            host[...] = out.get()
        self._vel_dev[s] = int(nt_available[0])
        si.block_timer('A8d D2H into host ring buffer', t0)

    def _resolve_seed(self):
        s = self.params['seed']
        if s is None:
            s = 12345 if si.settings.use_random_seed else int(np.random.SeedSequence().entropy % 2**63)
        self.info['seed'] = int(s)
        return np.uint64(s)

    def _upload_particles(self):
        """Copy particles to the GPU."""
        t0 = perf_counter()
        pp = si.class_roles.particle_properties
        N = si.run_info.particles_in_buffer
        if N >= 2**31 - 1:  # sort keys and permutation are 32-bit
            raise NotImplementedError(
                f'GPUSolver does not support: {N} particles on one device (limit 2^31-1)'
            )
        self.N = N
        if getattr(self, 'pdev', None) is not None:
            self._cnt_acc = (
                getattr(self, '_cnt_acc', 0) + self.pdev['counters'].get()
            )  # keep counts across re-uploads
        d = self.pdev = {
            name: cp.asarray(np.ascontiguousarray(pp[name].data[:N])) for name in self.PROPS if name in pp
        }
        nc = si.run_info.vector_components
        for name, shape, dt in [
            ('nz_cell', (N,), np.int32),
            ('z_fraction', (N,), np.float32),
            ('z_fraction_water_velocity', (N,), np.float32),
            ('friction_velocity', (N,), np.float64),
            ('degrees_per_meter', (N, 2), np.float64),
            ('v_temp', (N, nc), np.float64),
        ]:
            if name not in d:
                d[name] = cp.zeros(shape, dt)  # absent in 2D or non-geographic runs
        d['moving'] = cp.zeros(N, cp.uint8)
        d['alive'] = cp.zeros(N, cp.uint8)
        d['counters'] = cp.zeros(8, cp.uint64)
        d['sid'] = cp.asarray(pp['ID'].data[:N].astype(np.int64))  # random numbers are keyed by particle ID
        self.slot_of = cp.arange(N, dtype=cp.int64)  # host buffer index of each device entry
        if self.params['perturb_x0'] > 0 and not getattr(self, '_perturbed', False):
            self._perturb_positions(N)
        ptrs = [d[n].data.ptr for n in self.PROPS + self.DEVICE_ONLY + ['sid']] + [N]
        self.part_struct = cp.asarray(np.array(ptrs, np.int64))
        self.perm = None
        self._unsorted = True  # re-sort before the next step
        self.status_counts = cp.zeros(32, cp.uint32)
        self._t('GPU H2D particles', t0)

    def _download_particles(self):
        t0 = perf_counter()
        pp = si.class_roles.particle_properties
        slot = self.slot_of.get()
        for name, a in self.pdev.items():
            if name in pp and name in self.PROPS:
                pp[name].data[slot] = a.get()
        self._t('GPU D2H particles', t0)

    def _perturb_positions(self, N):
        self._perturbed = True
        pp = si.class_roles.particle_properties
        th = np.random.default_rng(777).uniform(0, 2 * np.pi, N)
        dx = self.params['perturb_x0'] * np.stack([np.cos(th), np.sin(th)], 1)
        if si.settings.use_geographic_coords:
            lat = np.deg2rad(pp['x'].data[:N, 1])
            dx = dx / np.stack([111320.0 * np.cos(lat), np.full(N, 110540.0)], 1)
        self.pdev['x'][:, :2] += cp.asarray(dx)

    def _maybe_sort(self, nt):
        """Sort particles by cell for faster memory access."""
        k = self.params['sort_interval']
        if k <= 0 or (nt % k != 0 and not self._unsorted):
            return
        self._unsorted = False
        t0 = perf_counter()
        N = self.N
        keys = cp.empty(N, cp.uint32)
        idx = cp.empty(N, cp.int32)
        self.kern['k_sort_keys'](*self._launch(N), (self.part_struct, self.dev['cell_rank'], keys, idx))
        order = cp.argsort(keys)
        if self.params['sort_mode'] == 'perm':
            self.perm = order.astype(cp.int32)
        else:
            for name, arr in self.pdev.items():
                if name != 'counters':
                    arr[...] = arr[order]
            self.slot_of[...] = self.slot_of[order]
        self._t('GPU sort', t0)

    def _counts(self):
        t0 = perf_counter()
        self.status_counts.fill(0)
        self.kern['k_status_counts']((80,), (256,), (self.part_struct, self.status_counts))
        c = self.status_counts.get()
        counts = {k: int(c[v + 16]) for k, v in si.particle_status_flags.items()}
        self._t('GPU status counts', t0)
        return counts

    def _launch(self, n):
        bs = self.params['block_size']
        return ((n + bs - 1) // bs,), (bs,)

    def _rw(self):
        """Random-walk scale per component, or null without dispersion."""
        if not si.settings.use_dispersion:
            return np.uint64(0)
        if not hasattr(self, '_rw_dev'):
            self._rw_dev = cp.asarray(
                np.asarray(si.core_class_roles.dispersion.info['random_walk_velocity'], np.float64)
            )
        return self._rw_dev

    def _perm(self):
        return self.perm if self.perm is not None else np.uint64(0)

    def _rk_step(self, t1, dt, nt):
        r = si.core_class_roles.field_group_manager.reader
        (tw0, u0), (tw1, u1), (tw2, u2) = tw_of(r, t1), tw_of(r, t1 + 0.5 * dt), tw_of(r, t1 + dt)
        self._check_slots(u0 + u1 + u2)
        gp, pp, launch, K = self.grid_struct, self.part_struct, self._launch(self.N), self.kern
        t0 = perf_counter()
        if self.params['gpu_mode'] == 'fused':
            K['k_rk4_fused'](
                *launch,
                (gp, pp, self._perm(), tw0, tw1, tw2, np.float64(dt), self._rw(), self._seed, np.uint64(nt)),
            )
        else:
            K['k_begin_step'](*launch, (gp, pp, self._rw(), self._seed, np.uint64(nt)))
            for stage, (tw, at_x0) in enumerate([(tw0, 1), (tw1, 0), (tw1, 0), (tw2, 0)], start=1):
                K['k_walk'](*launch, (gp, pp, np.int32(0), np.int32(at_x0)))
                K['k_fix'](*launch, (gp, pp))
                K['k_vertical'](*launch, (gp, pp, np.int32(0), np.int32(at_x0), tw))
                K['k_interp_vel'](*launch, (gp, pp, tw))
                K['k_rk_update'](*launch, (gp, pp, np.int32(stage), np.float64(dt)))
        self._t('GPU RK4 step', t0)

    def _bookkeeping(self, nt2, t2):
        """Locate particles at t2, update their properties, then dry-cell index and tidal stranding."""
        r = si.core_class_roles.field_group_manager.reader
        tw, used = tw_of(r, t2)
        self._check_slots(used)
        gp, pp, launch, K = self.grid_struct, self.part_struct, self._launch(self.N), self.kern
        n_locates = self.params['bookkeeping_locates']
        t0 = perf_counter()
        if self.params['gpu_mode'] == 'fused':
            K['k_bookkeep_locate'](
                *launch, (gp, pp, self._perm(), tw, np.float64(t2), np.int32(n_locates), np.int32(1))
            )
        else:
            for _ in range(n_locates):
                K['k_set_alive'](*launch, (pp,))
                K['k_walk'](*launch, (gp, pp, np.int32(1), np.int32(0)))
                K['k_fix'](*launch, (gp, pp))
                K['k_vertical'](*launch, (gp, pp, np.int32(1), np.int32(0), tw))
            if n_locates == 1:
                K['k_set_alive'](*launch, (pp,))
            K['k_update_props'](*launch, (gp, pp, tw, np.float64(t2)))
        self._t('GPU bookkeeping locate+props', t0)
        t0 = perf_counter()
        K['k_dry_index'](*self._launch(self.dev['tri'].shape[0]), (gp, tw))
        K['k_stranding'](*launch, (gp, pp))
        if self.resuspension is not None:
            factor, critical = self.resuspension
            K['k_resuspend'](
                *launch,
                (
                    gp,
                    pp,
                    np.float64(factor),
                    np.float64(critical),
                    self._seed,
                    np.uint64(nt2),
                    np.float64(self.params['resuspension_test_draw']),
                ),
            )
        self._t('GPU dry index+stranding', t0)

    def _check_slots(self, used):
        """Check that each buffer slot holds the expected hydro step."""
        lookahead = self.params['io_mode'] != 'sync'
        for s, step in used:
            held = self._dev_steps.get(s) if lookahead else self.slot_step[s]
            if held == step:
                continue
            if lookahead:
                raise RuntimeError(
                    f'GPUSolver: device slot {s} holds hydro step {held}, interpolation needs {step}'
                )
            # the CPU reads the same stale slot here (see patches/0002)
            self.info['stale_slot_reads'] = self.info.get('stale_slot_reads', 0) + 1

    def _fields_sync(self, t1):
        """Read with the stock reader, then upload changed slots."""
        t0 = perf_counter()
        si.core_class_roles.field_group_manager.update_readers(t1)
        si.block_timer('Reading hindcast', t0)
        t0 = perf_counter()
        self._fields_sync_slots()
        self._t('GPU H2D fields', t0)

    def _fields_sync_slots(self, force=False):
        r = si.core_class_roles.field_group_manager.reader
        held = np.full(self.slot_step.shape, -1, np.int64)
        for st in r.info['buffer_info']['time_steps_in_buffer']:
            held[int(st) % held.size] = int(st)
        nb0 = r.info['buffer_info'].get('nt_buffer0')
        if nb0 != getattr(self, '_last_nt_buffer0', None):  # buffer was refilled
            self._last_nt_buffer0 = nb0
            force = True
        for s in range(held.size):
            if held[s] == self.slot_step[s] and not force:
                continue
            if held[s] < 0 and not force:
                continue
            self._upload_slot(s)
            self.slot_step[s] = held[s]

    def _upload_slot(self, s, st=None):
        r = si.core_class_roles.field_group_manager.reader
        d = self.dev
        if st is None or self._vel_dev.get(s) != st:  # skip if A8 already put it on the GPU
            d['vel'][s].set(np.asarray(r.fields['water_velocity'].data[s], dtype=d['vel'].dtype))
            getattr(self, '_vel_dev', {}).pop(s, None)
        d['tide'][s].set(np.ascontiguousarray(r.fields['tide'].data[s, :, 0, 0]))
        if self.has_fric:
            d['fric'][s].set(np.ascontiguousarray(r.fields['friction_velocity'].data[s, :, 0, 0]))
        d['dry_buf'][s].set(r.grid['is_dry_cell_buffer'][s])
        self.info['field_bytes_uploaded'] = (
            self.info.get('field_bytes_uploaded', 0) + r.fields['water_velocity'].data[s].nbytes
        )

    # The host reads the next hydro step while the GPU is busy.
    def _init_lookahead(self):
        self._host_steps = {
            int(s)
            for s in si.core_class_roles.field_group_manager.reader.info['buffer_info'][
                'time_steps_in_buffer'
            ]
        }
        self._dev_steps = {
            s % si.settings.time_buffer_size: s for s in self._host_steps
        }  # slot -> hydro step
        self._need_last = None
        self._m_last = None

    def _fields_lookahead(self, t1, dt):
        """Make sure the hydro steps this step needs are on the GPU."""
        r = si.core_class_roles.field_group_manager.reader
        m = int(r.time_to_hydro_model_index(t1))
        new_interval = m != self._m_last
        self._m_last = m
        need = self._steps_needed(t1, dt)
        if need != self._need_last:
            self._need_last = need
            for s in need:
                if s not in self._host_steps:
                    self._read_step(s, 'Reading hindcast (not hidden)')
            t0 = perf_counter()
            for st in need:
                s = st % si.settings.time_buffer_size
                if self._dev_steps.get(s) == st:
                    continue
                if st not in self._host_steps:
                    raise RuntimeError(f'GPUSolver: hydro step {st} is not in the host buffer')
                self._upload_slot(s, st)
                self._dev_steps[s] = st
            si.block_timer('GPU H2D fields', t0)
        return m, new_interval

    def _prefetch(self, m, new_interval, nt2, t2, is_last, dt):
        """Read hydro step m+2 while the GPU runs."""
        r = si.core_class_roles.field_group_manager.reader
        if self.params['io_mode'] == 'lookahead':
            due = new_interval
        else:
            due = not is_last and int(r.time_to_hydro_model_index(t2 + dt)) != m
        if due and m + 2 < r.info['total_time_steps'] and (m + 2) not in self._host_steps:
            self._read_step(m + 2, 'Reading hindcast (overlapped)')

    def _steps_needed(self, t1, dt):
        """Hydro steps used by the step from t1 to t1 + dt."""
        r = si.core_class_roles.field_group_manager.reader
        md = int(si.run_info.model_direction)
        steps = set()
        for t in (t1, t1 + dt):
            m = int(r.time_to_hydro_model_index(t))
            steps.update((m, m + md))
        steps = sorted(s for s in steps if 0 <= s < r.info['total_time_steps'])
        if len(steps) > si.settings.time_buffer_size:
            raise NotImplementedError(
                f'GPUSolver does not support: io_mode={self.params["io_mode"]} with a time step '
                f'spanning {len(steps)} hydro steps and time_buffer_size={si.settings.time_buffer_size}'
            )
        return steps

    def _read_step(self, nt, label):
        """Read one hydro step into the buffer."""
        from oceantracker.reader._base_all_readers import ReaderField

        t0 = perf_counter()
        r = si.core_class_roles.field_group_manager.reader
        nt_available = np.array([nt], dtype=np.int64)
        buffer_index = r.hydro_model_index_to_buffer_index(nt_available)
        r._current_buffer_index = buffer_index
        r.update_tide_field(buffer_index, nt_available)
        r.read_time_varying_grid_variables(nt_available, buffer_index)
        if self.dregrid:
            self._velocity_on_device(r, int(buffer_index[0]), nt_available)
        else:
            r.update_water_velocity_field(buffer_index, nt_available)
        for name, field in r.fields.items():
            if not isinstance(field, ReaderField) or not field.is_time_varying():
                continue
            if name in ['tide', 'water_velocity']:
                continue
            data = r.read_field_data(name, field, nt_available)
            if field.is3D() and r.params['regrid_z_to_sigma_levels']:
                regrid = r._vertical_regrid_Slayer_or_LSC_grid_to_uniform_sigma
                if 'buffer_index' in inspect.signature(regrid).parameters:  # patched reader
                    data = regrid(name, data, buffer_index)
                else:
                    data = regrid(name, data)
            field.data[buffer_index, ...] = data
        r.read_dry_cell_data(nt_available, buffer_index)
        for name, field in r.fields.items():
            if field.is_time_varying() and not isinstance(field, ReaderField):
                field.update(r.fields, r.grid, buffer_index)
        B = si.settings.time_buffer_size
        self._host_steps = {s for s in self._host_steps if s % B != nt % B} | {int(nt)}
        r.info['buffer_info']['time_steps_in_buffer'] = sorted(self._host_steps)
        si.block_timer(label, t0)
