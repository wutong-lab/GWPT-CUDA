"""Discarded cold preparation, one stratified PT handoff, then frozen sampling."""

import hashlib
import numpy as np

from ._backend import generic_model as gm
from . import sampler_opt, pilot_fisher, joint, spin_plane
from .discarded_phases import snapshot
from .proposal_adaptation import ProposalMetric, proposal_cholesky
from .spin_mode import maybe_install_spin_mode
from .launch_search import digest, require

BETAS = (1.0, 0.72, 0.50, 0.33, 0.20, 0.10, 0.035, 0.02)
NAMES = ("logL", "Mc", "q", "chi_eff", "chi_p", "dL", "cos_jn")
PERIODS = {j: gm.PERIODS[k] for j, k in enumerate(gm.SOURCE) if k in gm.PERIODS}


def joint_for(plan):
    if plan.get("sky_kernel") == "et_orbit":
        from . import et_joint
        return et_joint
    return joint


def plan_for(seed, smoke=False, walkers=32, candidates=512):
    seeds = [int(x) for x in np.random.SeedSequence(seed).generate_state(5, dtype=np.uint64)]
    require(len(set(seeds)) == 5, "repeated substream")
    return dict(
        profile="smoke" if smoke else "long",
        seeds=seeds,
        candidates=32 if smoke else candidates, walkers=walkers, max_levels=12, insert_below=0.15,
        generations=4 if smoke else 600,
        cold=32 if smoke else 512,
        ladder=32 if smoke else 512,
        learn=64 if smoke else 1024,
        adapt_interval=16 if smoke else 128,
        fit_interval=32 if smoke else 256,
        window=16 if smoke else 256,
        stride=2 if smoke else 8,
        max_settle=32 if smoke else 1536,
        retained=64 if smoke else 10000,
        checkpoint=32 if smoke else 512,
        betas=list(BETAS),
        min_swap=0.05,
        max_drift=0.5,
        parent_delta=40.0,
        mode_jump_every=32,
        ring_points=64 if smoke else 512,
        joint_weights=list(joint.WEIGHTS),
        joint_width=list(joint.WIDTH),
        spin_mode="cd_swap",
        spin_plane=dict(schedule="pt_iteration_mod8_eq5", weight="q_squared", fixed="h1_h2_S", version=1),
        directed_scale=2.0,
    )


def allocation(scores, max_gap):
    """No reweighting during MCMC. Discarded seed generation only."""
    scores = np.asarray(scores)
    require(scores.shape == (4,) and np.isfinite(scores).all(), "invalid population scores")
    order = np.argsort(-scores, kind="stable")
    good = order[scores[order] >= scores.max() - max_gap]
    # Reserve one champion per viewing hemisphere, even at a poor relative
    # score. Other remote failures can use a competitive peer or the best center.
    # The discarded Markov chain is free to leave either side immediately.
    champions = {int(np.argmax(scores[:2])), 2 + int(np.argmax(scores[2:]))}
    result = np.arange(4)
    for i in order[len(good) :]:
        if i in champions:
            continue
        same = good[(good // 2) == (i // 2)]
        result[i] = same[0] if len(same) else good[0]
    return result


def layout(seed, walkers=32):
    """Each PT layer gets 8 points per population; each point occurs twice.
    Adjacent layers start with disjoint parent indices.
    """
    rng = np.random.default_rng(seed)
    a = np.array([rng.permutation(32) + 32 * i for i in range(4)]).reshape(4, 4, 8)
    ix = np.array([rng.permutation(a[:, k % 4].ravel()) for k in range(8)])
    require(np.all(np.bincount(ix.ravel(), minlength=128) == 2), "bad PT allocation")
    if walkers==64:
        # Same original 32 per layer, plus the diametrically paired block.
        ix=np.concatenate([ix,np.roll(ix,2,axis=0)],axis=1)
    require(ix.shape==(8,walkers) and all(len(set(r))==walkers for r in ix),"bad walker layout")
    return ix


def classes(model):
    if hasattr(model, "ndet"):
        import ordinary_net as native
    else:
        native = gm._load("_launch_ordinary", gm.FROZEN / "code/ordinary_cuda.py")
    from gwpe_cuda.tempered_transport_candidate import TemperedTransportSampler

    class Anchored(native.BatchedOrdinaryCUDA):
        def move(self, label, indices, kind, adapt):
            if kind == "metric" and not hasattr(self, "proposal_metric"):
                # This legacy kernel uses self.chol[group,walker] with no
                # position-dependent component selection. No edits to frozen code.
                return TemperedTransportSampler.move(self, label, indices, kind, adapt)
            return super().move(label, indices, kind, adapt)

    model._catalog_sampler_class = Anchored
    maybe_install_spin_mode(model, 2.0, "cd_swap")
    model._catalog_sampler_class = spin_plane.install(model._catalog_sampler_class)
    return Anchored, model._catalog_sampler_class


def new_sampler(model, cls, x, cov, betas, seed):
    s = cls(model, x, cov, np.asarray(betas), seed, anchors=x, width=0.35)
    if len(betas) > 1:
        s.swap_temperatures = lambda: sampler_opt.swap_temperatures(s)
    s.mode_jump_attempts = s.mode_jump_accepted = 0
    return s


def geometry(transport, x, c, stage):
    # Diagonal regularizer in native coordinates, NOT the physical parameter prior.
    v = np.array([PERIODS[j] ** 2 / 12 if j in PERIODS else 1.5**2 for j in range(14)])
    reg = np.broadcast_to(np.diag(v), (*x.shape[:2], 14, 14))
    cov, record = pilot_fisher.build_metrics(transport, x, reg, np.ones(len(x)))
    record["stage"] = stage
    c["fisher"].append(record)
    require(np.isfinite(cov).all(), "nonfinite Fisher geometry")
    require(len(record["fallback_anchors"]) <= len(x.reshape(-1, x.shape[-1])) // 8, "excess Fisher fallbacks")
    return cov


def centers(model, transport, search, c, plan):
    cp = model.cp
    p = search.physical
    x, result = transport.from_ordinary(cp.asarray(model.internal_from_physical(p.copy())))
    require(bool(cp.all(result["valid"])), "search center outside target")
    score = cp.asnumpy(result["log_likelihood"])
    error = float(np.max(np.abs(score - search.best)))
    require(error < 1.0e-5, f"profile vs full target mismatch {error}")
    # Fresh waveform and direct frequency-domain sum with all detector calibration
    # entries displaced. This catches errors shared by cached transport calls.
    probe = p.copy()
    probe[:, 15:] = np.linspace(-0.6, 0.6, p.shape[-1] - 15)[None, :] * np.resize([1.0, -1.0, 0.7, -0.7],len(p))[:, None]
    ordinary = cp.asarray(model.internal_from_physical(probe))
    _, replayed = transport.from_ordinary(ordinary)
    probe_p, _, ok = model.physical_from_internal(ordinary, cp)
    require(bool(cp.all(ok & replayed["valid"])), "invalid calibration replay")
    direct = model.likelihood_from_waveforms_device(probe_p, model.waveforms_device(probe_p))
    cal_error = float(cp.max(cp.abs(direct - replayed["log_likelihood"])))
    require(cal_error < 1.0e-5, f"calibrated likelihood replay mismatch {cal_error}")
    if plan.get("sky_kernel") == "et_orbit":
        require(len(p)==8 and np.ptp(score) <= plan["parent_delta"]+1e-5, "ET candidate below score cut")
        parent = np.arange(8)
    else:
        parent = allocation(score, plan["parent_delta"])
    c["optimizer"] = dict(
        best_logL=score.tolist(),
        target_error=error,
        calibrated_target_error=cal_error,
        source15=p[:, :15].tolist(),
        parents=parent.tolist(),
        distinct_parents=len(set(c["pairing"]["selected"])) if plan.get("sky_kernel")=="et_orbit" else len(set(parent)),
        initial_digest=search.initial,
        frozen_calibration_only_during_search=True,
    )
    x = cp.asnumpy(x)
    cov = geometry(transport, x[:, None, :], c, "centers")[:, 0]
    return x[parent], cov[parent], score[parent]


def cold_start(model, cls, transport, search, c, plan):
    cp = model.cp
    centers_x, C, ll = centers(model, transport, search, c, plan)
    rng = np.random.default_rng(plan["seeds"][1])
    src = list(gm.SOURCE)
    groups, dim = centers_x.shape
    count = 128 // groups
    local = np.einsum("gij,gwj->gwi", np.linalg.cholesky(C), rng.standard_normal((groups, count, 14)))
    # Jitter all coordinates. Backtracking is restricted to initialization.
    dx = 0.10 * rng.standard_normal((groups, count, dim))
    dx[..., src] = 0.22 * local
    dx[..., 10] *= 7.0
    start = np.repeat(centers_x[:, None, :], count, axis=1).reshape(-1, dim)
    dx = dx.reshape(-1, dim)
    lower = np.repeat(ll, count) - 36.0
    pinned = np.empty_like(start)
    pending = np.arange(128)
    retries = []
    for power in range(9):
        trial = model.normalize_positions_device(cp.asarray(start[pending] + dx[pending] * 0.5**power))
        result = transport.evaluate(trial)
        ok = cp.asnumpy(result["valid"]) & (cp.asnumpy(result["log_likelihood"]) >= lower[pending])
        pinned[pending[ok]] = cp.asnumpy(trial)[ok]
        pending = pending[~ok]
        retries.append(int(len(pending)))
        if not len(pending):
            break
    require(not len(pending) and len(np.unique(pinned, axis=0)) == 128, "bad initial cloud")
    x = pinned.reshape(4, 32, dim)
    c["cloud"] = dict(rows=128, remaining=retries, sha256=digest(x))
    cov = geometry(transport, x, c, "cloud")
    s = new_sampler(model, cls, x, cov, [1.0], plan["seeds"][2])
    c["cold_begin"] = state_summary(s)
    return s


def state_summary(s):
    cp = s.cp
    ll, p = cp.asnumpy(s.ll), cp.asnumpy(s.physical)
    require(
        np.isfinite(ll).all() and np.isfinite(p).all() and bool(cp.all(cp.isfinite(s.lp))),
        "nonfinite live state",
    )
    q = p[..., 1]
    return dict(
        iteration=int(s.iteration),
        q50=np.median(q, axis=1).tolist(),
        low_q=np.mean(q < 0.8, axis=1).tolist(),
        logL50=np.median(ll, axis=1).tolist(),
        logLmax=ll.max(axis=1).tolist(),
        positive_cos=np.mean(np.cos(p[..., 8]) > 0, axis=1).tolist(),
    )


def rebuild(model, cls, s, c, plan):
    x = s.cp.asnumpy(s.x)
    cov = geometry(s.transport, x, c, "handoff")
    idx = layout(plan["seeds"][3], plan["walkers"])
    betas = np.array(plan["betas"])
    base = cov.reshape(-1, 14, 14)[idx]
    start = x.reshape(-1, x.shape[-1])[idx]
    pt = new_sampler(model, cls, start, base / betas[:, None, None, None], betas, plan["seeds"][4])
    pt.cold_metrics = {"base": base}
    # Intentional full reconstruction. Catch stale waveforms, transforms or calibration caches.
    ll_err = float(np.max(np.abs(s.cp.asnumpy(s.ll).ravel()[idx] - pt.cp.asnumpy(pt.ll))))
    lp_err = float(np.max(np.abs(s.cp.asnumpy(s.lp).ravel()[idx] - pt.cp.asnumpy(pt.lp))))
    require(ll_err < 1.0e-6 and lp_err < 1.0e-6, "cold -> PT replay mismatch")
    c["handoff"] = dict(
        cold=state_summary(s),
        initial_pt=state_summary(pt),
        positions=digest(start),
        base_covariance=digest(base),
        indices=idx.tolist(),
        max_ll_error=ll_err,
        max_lp_error=lp_err,
        unique_ancestors=int(len(np.unique(idx))),
    )
    return pt


def reset_counts(s):
    s.swap_counts.fill(0)
    s.visited_hot.fill(False)
    s.round_trips.fill(0)
    s.counts = {k: [0, 0] for k in s.counts}
    s.mode_jump_attempts = s.mode_jump_accepted = 0


def adapt_ladder(s, c, plan):
    now = s.swap_counts
    delta = now - np.asarray(c["last_adapt"])
    rate = delta[:, 0] / np.maximum(delta[:, 1], 1)
    c["last_adapt"] = now.tolist()
    step = c["phase_sweeps"]
    # First block can retain cloned-state memory. Leave it out of spacing updates.
    if step > plan["adapt_interval"]:
        eta = 0.5 / (1.0 + len(c["ladder_log"]) / 16.0) ** 0.6
        gaps = np.maximum(-np.diff(s.betas) * np.exp(eta * (rate - rate.mean())), 1.0e-6)
        gaps *= (1.0 - plan["betas"][-1]) / gaps.sum()
        b = np.r_[1.0, 1.0 - np.cumsum(gaps)]
        b[-1] = plan["betas"][-1]
        require(np.all(np.diff(b) < 0), "bad ladder")
        s.betas, s.beta = b, s.cp.asarray(b)
        s.chol = s.cp.asarray(np.linalg.cholesky(s.cold_metrics["base"] / b[:, None, None, None]))
    c["ladder_log"].append(dict(sweep=step, swap=rate.tolist(), betas=s.betas.tolist()))


def fit(s, src, ridge, c):
    a, b = (np.concatenate(tuple(x), axis=1) for x in (src, ridge))
    metric = ProposalMetric(
        np.stack([proposal_cholesky(t, PERIODS) for t in a]),
        np.stack([proposal_cholesky(t, {}) for t in b]),
    )
    first = not hasattr(s, "proposal_metric")
    metric.install(s)
    s.cold_metrics = {}
    if first:
        s.scales["transport_metric"].fill(0.45)
        s.scales["aligned_ridge"].fill(0.5)
    c["fits"].append(dict(sweep=c["phase_sweeps"], frames=len(src), metric=s.metric_hash))


def freeze(s):
    h = hashlib.sha256(np.ascontiguousarray(s.betas).tobytes())
    for v in (
        s.beta,
        s.centers,
        s.bank_chol,
        s.chol,
        s.widths,
        s.aligned_chol,
        *(s.scales[k] for k in sorted(s.scales)),
    ):
        h.update(np.ascontiguousarray(s.cp.asnumpy(v)).tobytes())
    return h.hexdigest()


def observe(s, c):
    # Use block means/second moments. No adaptation or selection using q, modes or reference.
    p = s.cp.asnumpy(s.physical[0])
    ll = s.cp.asnumpy(s.ll)
    q, a, b, t, u = p[:, 1:6].T
    ce = (a * np.cos(t) + q * b * np.cos(u)) / (1 + q)
    chi = np.maximum(a * np.sin(t), q * (4 * q + 3) / (4 + 3 * q) * b * np.sin(u))
    z = np.column_stack((ll[0], p[:, 0], q, ce, chi, p[:, 10], np.cos(p[:, 8])))
    require(np.isfinite(z).all() and np.isfinite(ll).all(), "invalid monitor")
    c["frames"].append(
        [
            z.mean(0).tolist(),
            z.var(0).tolist(),
            q.tolist(),
            np.median(ll, axis=1).tolist(),
            float(np.mean(z[:, 6] > 0)),
        ]
    )


def window(s, c, plan):
    f = c["frames"]
    require(len(f) == plan["window"] // plan["stride"], "missing monitor frames")
    means, variances, q, ll, hemi = map(np.asarray, zip(*f))
    c["frames"] = []
    mu, sd = means.mean(0), np.sqrt(variances.mean(0) + means.var(0))
    delta = s.swap_counts - np.asarray(c["last_swaps"])
    c["last_swaps"] = s.swap_counts.tolist()
    swap = delta[:, 0] / np.maximum(delta[:, 1], 1)
    visits = int(s.round_trips.sum())
    new = visits - c["last_visits"]
    c["last_visits"] = visits
    old = c["windows"][-1] if c["windows"] else None
    drift = (
        np.abs(mu - old["mean"]) / np.maximum(np.sqrt((sd**2 + np.square(old["sd"])) / 2), 1.0e-12)
        if old
        else None
    )
    bad = []
    if drift is None or np.any(drift > plan["max_drift"]):
        bad.append("drift")
    if np.any(sd <= 1.0e-10):
        bad.append("spread")
    if np.any(swap < plan["min_swap"]):
        bad.append("swap")
    if new <= 0:
        bad.append("return")
    record = dict(
        phase=c["phase"],
        sweep=c["phase_sweeps"],
        mean=mu.tolist(),
        sd=sd.tolist(),
        drift=dict(zip(NAMES, drift.tolist())) if drift is not None else None,
        q50=float(np.median(q)),
        low_q=float(np.mean(q < 0.8)),
        positive_cos=float(hemi.mean()),
        median_frame_logL_by_level=np.median(ll, axis=0).tolist(),
        swap=swap.tolist(),
        returns_new=new,
        failed=bad,
        stable=not bad,
    )
    c["windows"].append(record)
    return bool(old and old["phase"] == "settle" and old["stable"] and record["stable"])


def transition(c, name):
    c["phase"] = name
    c["phase_sweeps"] = 0


def advance(s, c, src, ridge, plan, pt_class):
    from gwpe_cuda.tempered_transport_candidate import TemperedTransportSampler

    stage = c["phase"]
    if stage == "cold":
        TemperedTransportSampler.step(s, True)
    else:
        require(stage in ("ladder", "learn", "settle"), "invalid preparation phase")
        s.step(stage != "settle")
    c["phase_sweeps"] += 1
    k = c["phase_sweeps"]
    if stage != "cold" and k % plan["mode_jump_every"] == 0:
        joint_for(plan).jump(s, c, stage)
    if stage == "cold":
        if k % plan["window"] == 0:
            c["cold_log"].append(state_summary(s))
        if k == plan["cold"] // 2:
            cov = geometry(s.transport, s.cp.asnumpy(s.x), c, "cold_mid")
            s.chol = s.cp.asarray(np.linalg.cholesky(cov))
        if k == plan["cold"]:
            s = rebuild(s.model, pt_class, s, c, plan)
            transition(c, "ladder")
        return s
    if stage == "ladder":
        if k % plan["adapt_interval"] == 0:
            adapt_ladder(s, c, plan)
        if k == plan["ladder"]:
            from .grow_ladder import maybe_grow
            grown=maybe_grow(s,c,plan,pt_class,new_sampler)
            if grown is not s:
                return grown
            c["levels"]=len(s.betas)
            reset_counts(s)
            transition(c, "learn")
        return s
    if k % plan["stride"] == 0:
        observe(s, c)
        if stage == "learn":
            a, b = snapshot(s)
            src.append(a)
            ridge.append(b)
    ready = window(s, c, plan) if k % plan["window"] == 0 else False
    if stage == "learn":
        if k % plan["fit_interval"] == 0:
            fit(s, src, ridge, c)
        if k == plan["learn"]:
            c["frozen"] = freeze(s)
            src.clear()
            ridge.clear()
            reset_counts(s)
            c["last_swaps"] = s.swap_counts.tolist()
            c["last_visits"] = 0
            transition(c, "settle")
    elif ready or (plan["profile"] == "smoke" and k == plan["max_settle"]):
        require(freeze(s) == c["frozen"], "proposal changed after freezing")
        c["ready"] = bool(ready)
        c["settled"] = k
        reset_counts(s)
        transition(c, "production")
    elif k == plan["max_settle"]:
        transition(c, "blocked")
    return s
