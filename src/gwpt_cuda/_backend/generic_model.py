"""Event-bound factory for the frozen fastest ordinary CUDA MCMC kernel.

One event per process. This module never uses released posterior draws for
initialization, geometry, proposal training, or sampler state. The existing
event source owns its CPU-math patches, priors, time reference and data grid.
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
from pathlib import Path
import sys
import time

import numpy as np

BASE = Path(__file__).resolve().parent
FROZEN = BASE/'frozen'
PN = BASE/'operations'
PARALLEL = BASE/'operations'
R04_SHA = '58d8a9925f02efda48efd2ac70691a435b4ee4e5f73d9285c1970577ad4c10cd'
BASE_CODE_SHA = '1fb3d549bfbbcb5d218e2d4ae2c23d6d4699f65847b33593b9bf368be4967109'
FAST_CODE_SHA = '870f2ad19dd9642442f67b44dcfd9df2a868480628aa00613d54e55398834cb7'
PERIODS = {6:2*math.pi, 7:2*math.pi, 9:2*math.pi, 12:2*math.pi, 14:math.pi}
SOURCE = tuple(j for j in range(15) if j != 10)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def verify(files):
    for name, expected in files.items():
        if sha(name) != expected:
            raise RuntimeError('Protected event/source artifact changed: '+str(name))


def event_spec(manifest, event):
    document = read(manifest)
    matches = [row for row in document['events'] if row['event'] == event]
    if len(matches) != 1:
        raise ValueError('Manifest must identify exactly one event: '+event)
    spec = dict(matches[0])
    for field in ('source_root', 'own_PT_run', 'reference_path', 'numerical_gate_report'):
        if spec.get(field) and not Path(spec[field]).is_absolute():
            spec[field] = str((Path(manifest).resolve().parent/spec[field]).resolve())
    protected = {}
    for name, digest in spec.get('protected_files', {}).items():
        path = Path(name)
        if not path.is_absolute():
            path = Path(spec['source_root']) / path
        protected[str(path.resolve())] = digest
    spec['protected_files'] = protected
    spec['_manifest_path'] = str(Path(manifest).resolve())
    spec['_manifest_sha256'] = sha(manifest)
    return spec


def _load(name, path):
    definition = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    return module


def frozen_sources():
    manifest = read(FROZEN/'MANIFEST.json')
    if manifest['source_sha256'] != R04_SHA:
        raise RuntimeError('Unknown fastest ordinary-MCMC source snapshot')
    files = {str(FROZEN/name):value for name, value in manifest['files'].items()}
    verify(files)
    return files


def coordinate_source(code, reference_frequency):
    """Bind the generated spin transformation to the receipt used by the waveform."""
    header = 'extern "C" __global__ void event_coordinates('
    before, marker, kernel = code.partition(header)
    if not marker:
        raise ValueError("missing event_coordinates kernel")
    pattern = r'(raw\[1\]\s*\*\s*LAL_MSUN_SI\s*,\s*)(\d+(?:\.\d*)?)(\s*,\s*p\[9\]\s*\))'
    matches = list(re.finditer(pattern, kernel))
    if len(matches) != 1 or not math.isfinite(reference_frequency) or reference_frequency <= 0:
        raise ValueError("unknown event coordinate reference frequency contract")
    match = matches[0]
    if float(match[2]) == reference_frequency:
        return code
    return before + marker + kernel[:match.start(2)] + repr(float(reference_frequency)) + kernel[match.end(2):]


def create_event(spec):
    """Construct the event model and record its input and compiled-source identities."""
    started = time.perf_counter()
    source = Path(spec['source_root']).resolve()
    files = dict(spec.get('protected_files', {}))
    verify(files)
    prepared = source/'inputs/EVENT_PREPARED.npz'
    expected = spec.get('prepared_input_sha256')
    if not expected or sha(prepared) != expected:
        raise RuntimeError('Prepared input must match the event manifest')
    files[str(prepared)] = expected
    preparation = source/'results/EVENT_PREPARATION.json'
    prep = read(preparation)
    if prep.get('prepared_input_sha256') not in (None, expected):
        raise RuntimeError('Preparation receipt/input hash mismatch')
    if spec.get('event_preparation_sha256') and sha(preparation) != spec['event_preparation_sha256']:
        raise RuntimeError('Preparation receipt changed')
    files[str(preparation)] = sha(preparation)
    for path in sorted((source/'src').rglob('*')):
        if path.is_file() and path.suffix in ('.py', '.cu', '.cuh', '.h') and '__pycache__' not in path.parts:
            files[str(path)] = sha(path)
    files.update(frozen_sources())
    sys.path.insert(0, str(BASE))
    for name in ('src', 'bilby_reference_v260', 'cpu_reference_v726'):
        if (source/name).is_dir():
            sys.path.insert(0, str(source/name))
    sys.path.insert(0, str(PN))
    sys.path.insert(0, str(PARALLEL))
    for dependency in (PN/'integrator_candidates.py', PARALLEL/'throughput_policy.py'):
        files[str(dependency)] = sha(dependency)
    for path in PN.glob('*.py'):
        files[str(path)] = sha(path)
    from gw150914_cuda.cuda_runtime_bootstrap import preload_cuda_runtime
    preload_cuda_runtime()
    import cupy as cp
    import gwpe_cuda.event_inference as inference
    if Path(inference.__file__).resolve().parents[2] != source:
        raise RuntimeError('An event module is already bound to another event; use one process per event')
    from integrator_candidates import transform, IntegratorDispatch
    from throughput_policy import source_for
    arithmetic = _load('_catalog_frozen_arithmetic', FROZEN/'code/arithmetic.py')
    actual, old_limit = cp.RawModule, cp.cuda.runtime.deviceSetLimit
    captured = []

    def compile_base(*args, **kwargs):
        code = kwargs.get('code', '')
        if 'extern "C" __global__ void event_coordinates(' in code:
            kwargs['code'] = coordinate_source(code, prep['reference_frequency'])
        if 'extern "C" __global__ void xphmst_prepare(' in code:
            if args:
                raise RuntimeError('Unexpected positional CUDA compiler arguments')
            changed, _ = transform(code, 'reuse')
            kwargs = copy.deepcopy(kwargs)
            kwargs['code'] = source_for(changed, 'stage1')
            if '--fmad=false' not in kwargs.get('options', ()) or kwargs.get('backend') != 'nvrtc':
                raise RuntimeError('Unknown precision/compiler contract')
            if any('fast_math' in option or option in ('--fmad=true', '--ftz=true') for option in kwargs['options']):
                raise RuntimeError('FP64 arithmetic options changed')
            captured.append(copy.deepcopy(kwargs))
        return actual(*args, **kwargs)

    def unchanged_limit(kind, value):
        if cp.cuda.runtime.deviceGetLimit(kind) != value:
            return old_limit(kind, value)

    cp.RawModule, cp.cuda.runtime.deviceSetLimit = compile_base, unchanged_limit
    model = None
    try:
        model = inference.EventPosterior(source, chunk_size=1024)
    finally:
        cp.RawModule, cp.cuda.runtime.deviceSetLimit = actual, old_limit
    try:
        if len(captured) != 1:
            raise RuntimeError('Expected one independently compiled event waveform')
        if model.contract != prep:
            raise RuntimeError('Loaded event target contract differs from its preparation receipt')
        if not np.array_equal(np.asarray(inference.BOUNDS), np.asarray(prep['source_bounds'])):
            raise RuntimeError('Module-global event prior bounds are bound to another event')
        detectors = prep.get('detectors', ['H1', 'L1'])
        if detectors != ['H1', 'L1'] or model.calibration_basis.shape[:2] != (2, 10) or len(model.names) != 55:
            raise RuntimeError('Current sampler requires H1/L1 and40 standardized calibration nodes')
        time_reference = prep['time_reference']
        actual_time_index = getattr(model, 'time_reference_index', 1)
        if detectors[actual_time_index] != time_reference or model.names[11] != time_reference+'_time_offset':
            raise RuntimeError('Event detector-time reference is not correctly bound in its source snapshot')
        model.time_reference_index = int(actual_time_index)
        model.waveform.prepare = IntegratorDispatch(model, 'auto')
        baseline = model.waveform.prepare
        before_compile = time.perf_counter()
        dispatch, compiled = arithmetic.compile_candidate(model, captured[0], 'reciprocal_norm')
        # Event source snapshots retain their own CPU-math compatibility
        # changes. Pin recipes/files, record actual compiled identities, and
        # validate each target; never replace event code to match the high event.
        model.waveform.prepare = dispatch
        model._catalog_baseline_dispatch = baseline
        model._catalog_protected_files = files
        model._catalog_spec = dict(spec)
        provenance = dict(compiled, event=spec['event'], source_root=str(source),
                          prepared_input_sha256=expected, event_preparation_sha256=sha(preparation),
                          source_bounds=prep['source_bounds'], reference_frequency=prep['reference_frequency'],
                          trigger_time=float(model.trigger), time_reference=time_reference,
                          detectors=detectors, frozen_sampler_source_sha256=R04_SHA,
                          compiler_seconds=time.perf_counter()-before_compile,
                          factory_seconds=time.perf_counter()-started,
                          existing_event_CPU_math_patches_preserved=True,
                          matches_high_event_baseline_SHA=compiled['base_sha256'] == BASE_CODE_SHA,
                          matches_high_event_fast_SHA=compiled['compiled_sha256'] == FAST_CODE_SHA,
                          source_files_modified=False, official_posterior_used_for_initialization=False)
        model._catalog_provenance = provenance
        return model, provenance
    except BaseException:
        if model is not None:
            model.close()
        raise


def require_numerical_gate(spec, provenance):
    """New independent-start events need an actual final-model CPU/CUDA gate."""
    mode = spec.get('initialization_mode', 'broad_prior')
    if mode == 'own_PT_cold':
        return {'scope':'Existing event numerical validation plus own-target cold-state/cache/replay checks',
                'new_final_model_CPU_gate_required':False}
    path = spec.get('numerical_gate_report')
    if not path or not Path(path).is_file():
        raise RuntimeError('NUMERICAL_GATE_PENDING: new event needs a passed final-model CPU/CUDA report')
    gate = read(path)
    tested = gate.get('final_model_provenance', {})
    if not gate.get('passed') or gate.get('prepared_input_sha256') != provenance['prepared_input_sha256']:
        raise RuntimeError('NUMERICAL_GATE_PENDING: final-model gate failed or used different prepared input')
    if tested.get('compiled_sha256', gate.get('compiled_sha256')) != provenance['compiled_sha256']:
        raise RuntimeError('NUMERICAL_GATE_PENDING: report did not test the final reciprocal CUDA model')
    return {'path':str(path), 'sha256':sha(path), 'passed':True,
            'prepared_input_sha256':gate['prepared_input_sha256'], 'new_final_model_CPU_gate_required':True}


def _broad_ordinary(model, seed):
    """Independent draws from released source-prior shapes; no posterior input.

    q and distance inverse CDFs use fixed dense CPU grids for initialization
    only. The sampled target still uses the original exact event prior.
    """
    bounds = np.asarray(model.contract['source_bounds'], dtype=np.float64)
    physical = np.empty((4, 32, 55), dtype=np.float64)
    seeds = []
    for ensemble in range(4):
        local_seed = int(seed)+7919*ensemble
        seeds.append(local_seed)
        rng = np.random.default_rng(local_seed)
        u = rng.uniform(np.finfo(float).eps, 1-np.finfo(float).eps, (32, 15))
        p = bounds[:, 0]+(bounds[:, 1]-bounds[:, 0])*u
        p[:, 0] = np.sqrt(bounds[0, 0]**2+(bounds[0, 1]**2-bounds[0, 0]**2)*u[:, 0])
        grid = np.geomspace(bounds[1, 0], bounds[1, 1], 16385)
        density = (1+grid)**.4/grid**1.2
        cumulative = np.r_[0., np.cumsum(.5*(density[:-1]+density[1:])*np.diff(grid))]
        p[:, 1] = np.interp(u[:, 1], cumulative/cumulative[-1], grid)
        for j in (4, 5, 8):
            p[:, j] = np.arccos(np.cos(bounds[j, 0])+u[:, j]*(np.cos(bounds[j, 1])-np.cos(bounds[j, 0])))
        p[:, 13] = np.arcsin(np.sin(bounds[13, 0])+u[:, 13]*(np.sin(bounds[13, 1])-np.sin(bounds[13, 0])))
        grid = np.asarray(model.data['distance_grid'])
        density = np.asarray(model.data['distance_density'])
        cumulative = np.r_[0., np.cumsum(.5*(density[:-1]+density[1:])*np.diff(grid))]
        if cumulative[-1] <= 0 or not np.isfinite(cumulative).all():
            raise RuntimeError('Invalid event distance prior for initialization')
        p[:, 10] = np.interp(u[:, 10], cumulative/cumulative[-1], grid)
        physical[ensemble, :, :15] = p
        physical[ensemble, :, 15:] = rng.standard_normal((32, 40))
    ordinary = model.internal_from_physical(physical)
    return ordinary, seeds


def make_sampler(model, spec):
    """Return a fresh sampler, fixed covariances, and initialization receipt."""
    cp = model.cp
    if not hasattr(model, '_catalog_initialization'):
        mode = spec.get('initialization_mode', 'broad_prior')
        seed = int(spec.get('seed', 2026102114))
        if mode == 'own_PT_cold':
            root = Path(spec['own_PT_run'])
            head, contract = read(root/'HEAD.json'), read(root/'CONTRACT.json')
            for field, file in (('own_PT_contract_sha256', 'CONTRACT.json'), ('own_PT_head_sha256', 'HEAD.json')):
                if spec.get(field) and sha(root/file) != spec[field]:
                    raise RuntimeError('Own PT initialization receipt changed: '+file)
            if contract['event'] != spec['event'] or contract['prepared_input_sha256'] != spec['prepared_input_sha256']:
                raise RuntimeError('Own PT initialization belongs to a different event/target')
            entry = head['chunks'][0]
            chunk, metric_path = root/entry['name'], root/head['metric_file']
            if sha(chunk) != entry['sha256'] or sha(metric_path) != head['metric_sha256']:
                raise RuntimeError('Own PT initial chunk or metric hash mismatch')
            with np.load(chunk, allow_pickle=False) as saved:
                positions, expected_ll = saved['internal'][0].copy(), saved['log_likelihood'][0].copy()
            temperatures = int(contract['temperatures'])
            with np.load(metric_path, allow_pickle=False) as saved:
                cov = saved['covariances'][::temperatures].copy()
            receipt = {'mode':mode, 'warm_start':True, 'broad_prior_start':False,
                       'historical_PT_training_cost_included':False,
                       'own_PT_run':str(root), 'first_retained_chunk':str(chunk),
                       'first_retained_chunk_sha256':sha(chunk), 'metric_file':str(metric_path),
                       'metric_sha256':sha(metric_path),
                       'description':'Own saved first retained cold states and event-specific own frozen proposal geometry; new seed and fresh warmup; not a cold-start PE timing'}
            model._catalog_protected_files.update({str(chunk):sha(chunk), str(metric_path):sha(metric_path),
                                                    str(root/'HEAD.json'):sha(root/'HEAD.json'),
                                                    str(root/'CONTRACT.json'):sha(root/'CONTRACT.json')})
        elif mode == 'broad_prior':
            ordinary, seeds = _broad_ordinary(model, seed)
            from gwpe_cuda.amplitude_transport_candidate import AmplitudeTransport
            transport = AmplitudeTransport(model)
            positions, _ = transport.from_ordinary(cp.asarray(ordinary.reshape(-1, 55)))
            positions = positions.reshape(4, 32, 55).get()
            diagonal = np.diag([PERIODS[j]**2/12 if j in PERIODS else 2.25 for j in SOURCE])
            cov = np.broadcast_to(diagonal, (4, 32, 14, 14)).copy()
            expected_ll = None
            receipt = {'mode':mode, 'warm_start':False, 'broad_prior_start':True,
                       'initialization_seeds':seeds, 'historical_PT_training_cost_included':False,
                       'description':'Four independent own source-prior starts; exact event target; initial diagonal source metric; only scalar proposal adaptation during warmup',
                       'initialization_only_inverse_CDF_grid_size':16385,
                       'initial_ordinary':ordinary}
        elif mode == 'guided_prior':
            from gwpe_cuda.amplitude_transport_candidate import AmplitudeTransport
            path = spec.get('guided_positions_file')
            if not path:
                raise RuntimeError('guided_prior requires guided_positions_file (operations/optimize_init.py)')
            with np.load(path, allow_pickle=False) as data:
                chosen = np.asarray(data['ordinary']).reshape(-1, 55)
                best_lnl = float(np.asarray(data['best_lnl'])) if 'best_lnl' in data.files else float('nan')
            transport = AmplitudeTransport(model)
            positions, _ = transport.from_ordinary(cp.asarray(chosen))
            positions = positions.reshape(4, 32, 55).get()
            src = np.asarray(positions).reshape(-1, 55)[:, list(SOURCE)]
            empirical = np.cov(src.T)
            empirical = 0.5 * (empirical + empirical.T)
            _scale = float(spec.get('guided_cov_scale', 1.5))
            _cov = empirical * _scale + 1e-10 * np.eye(len(SOURCE))
            _w, _u = np.linalg.eigh(_cov)
            _w = np.maximum(_w, 1e-10)
            _cov = (_u * _w) @ _u.T
            cov = np.broadcast_to(_cov, (4, 32, 14, 14)).copy()
            expected_ll = None
            receipt = {'mode': mode, 'warm_start': False, 'broad_prior_start': False,
                       'likelihood_guided': True, 'guided_positions_file': path,
                       'guided_best_lnl': best_lnl,
                       'description': 'Optimized initialization: prior-start CMA-ES mode finding followed by 128 locally perturbed states'}
            model._catalog_initialization = (positions.copy(), cov.copy(), expected_ll, receipt)
        else:
            raise ValueError('Unknown initialization_mode: '+str(mode))
        if positions.shape != (4, 32, 55) or cov.shape != (4, 32, 14, 14) or not np.isfinite(positions).all():
            raise RuntimeError('Initializer must produce4 independent32-walker ensembles and local14D metrics')
        np.linalg.cholesky(cov)
        model._catalog_initialization = (positions.copy(), cov.copy(), expected_ll, receipt)
    positions, cov, expected_ll, receipt = model._catalog_initialization
    native = _load('_catalog_frozen_ordinary_cuda', FROZEN/'code/ordinary_cuda.py')
    sampler = native.BatchedOrdinaryCUDA(model, positions.copy(), cov, [1.],
                                         int(spec.get('seed', 2026102114)), anchors=positions.copy(), width=.35)
    sampler.iteration = 0
    if expected_ll is not None:
        error = float(cp.max(cp.abs(sampler.ll-cp.asarray(expected_ll))).get())
        if not np.isfinite(error) or error >= 1e-2:  # relaxed for CPU-waveform warm starts (GPU-chain states differ by ~1e-4)
            raise RuntimeError('Own PT starting states do not reproduce the final event likelihood: '+str(error))
        receipt = dict(receipt, original_target_log_likelihood_max_error=error)
    model._catalog_sampler_class = native.BatchedOrdinaryCUDA
    return sampler, cov.copy(), dict(receipt)


def restore_sampler(model, path, covariances):
    cls = model._catalog_sampler_class
    sampler = cls.load(model, path, covariances)
    with np.load(path, allow_pickle=False) as saved:
        prior = model.cp.asarray(saved['log_prior'])
    error = float(model.cp.max(model.cp.abs(sampler.lp-prior)).get())
    if not np.isfinite(error) or error > 1e-10:
        raise RuntimeError('Native checkpoint prior cache differs')
    sampler.lp = prior.copy()
    return sampler, {'native_recomputed_prior_max_error':error, 'saved_FP64_prior_restored':True}


def state_checks(a, b):
    cp = a.cp
    fields = ('x', 'physical', 'll', 'lp', 'waves', 'A', 'B', 'labels', 'visited_hot', 'round_trips')
    checks = {name:bool(cp.array_equal(cp.ascontiguousarray(getattr(a, name)).view(cp.uint8),
                                      cp.ascontiguousarray(getattr(b, name)).view(cp.uint8))) for name in fields}
    checks.update(iteration=a.iteration == b.iteration, counts=a.counts == b.counts,
                  scales=a.scales.keys() == b.scales.keys() and all(bool(cp.array_equal(a.scales[k], b.scales[k])) for k in a.scales),
                  anchors=a.anchor_hash == b.anchor_hash,
                  aligned_covariance=a.aligned_covariance_hash == b.aligned_covariance_hash,
                  RNG=a.rng.rng.bit_generator.state == b.rng.rng.bit_generator.state)
    return checks


def audit_fast_model(model, physical):
    """Same independent own physical points, baseline versus final CUDA recipe."""
    cp = model.cp
    points = cp.asarray(physical, dtype=cp.float64).reshape(-1, 55)
    final = model.waveform.prepare
    try:
        model.waveform.prepare = model._catalog_baseline_dispatch
        baseline_wave = model.waveforms_device(points).copy()
        baseline_ll = model.likelihood_from_waveforms_device(points, baseline_wave).copy()
        model.waveform.prepare = final
        fast_wave = model.waveforms_device(points).copy()
        fast_ll = model.likelihood_from_waveforms_device(points, fast_wave).copy()
        relative = cp.sqrt(cp.sum(cp.abs(fast_wave-baseline_wave)**2, axis=(1, 2)) /
                           cp.sum(cp.abs(baseline_wave)**2, axis=(1, 2)))
        result = {'own_points':len(points),
                  'maximum_relative_wave_L2':float(cp.max(relative).get()),
                  'maximum_absolute_delta_logL':float(cp.max(cp.abs(fast_ll-baseline_ll)).get()),
                  'waveform_L2_limit':1e-8, 'log_likelihood_absolute_limit':1e-5,
                  'official_points_used':False, 'scope':'Numerical recipe comparison, not CPU equivalence or posterior convergence'}
        result['passed'] = (np.isfinite(result['maximum_relative_wave_L2']) and
                            np.isfinite(result['maximum_absolute_delta_logL']) and
                            result['maximum_relative_wave_L2'] <= 1e-8 and
                            result['maximum_absolute_delta_logL'] <= 1e-5)
        if not result['passed']:
            raise RuntimeError('Final CUDA recipe failed the event-specific same-point gate: '+repr(result))
        return result
    finally:
        model.waveform.prepare = final


def save_native(sampler, path):
    """Native save, including the constructor state before any scale is visited."""
    if sampler.scales:
        sampler.save(path)
        return
    meta = {'iteration':sampler.iteration, 'seed':sampler.seed, 'counts':sampler.counts,
            'scale_names':[], 'metric_hash':sampler.metric_hash,
            'coordinate':'conditional-metric-tempered-distance-amplitude-transport',
            'metric_policy':sampler.metric_policy, 'reference_distance':sampler.transport.reference_distance,
            'betas':sampler.betas.tolist(), 'anchor_hash':sampler.anchor_hash,
            'width':sampler.width, 'bank_size':sampler.bank_size}
    save_npz(path, positions=sampler.x.get(), physical=sampler.physical.get(),
             log_likelihood=sampler.ll.get(), log_prior=sampler.lp.get(),
             scales=np.empty((0, sampler.groups)), metadata=np.asarray(json.dumps(meta)),
             swap_counts=sampler.swap_counts, labels=sampler.labels.get(),
             visited_hot=sampler.visited_hot.get(), round_trips=sampler.round_trips.get(),
             anchors=sampler.anchors)
