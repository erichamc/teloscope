# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Disposable acceleration prototypes; production behavior is unchanged.

Run with PYTHONPATH=. uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline
python scripts/benchmark_core_acceleration.py --suite all --output <json>.
All numerical inputs and cached operators are runtime arguments. Timings alternate
A/B order after compilation and warmup; every call is synchronized.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import statistics
import time

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
from biomarl.envs.core import fields, contacts
from biomarl.train import mappo


def error(a, b):
    aa = jax.tree.leaves(a)
    bb = jax.tree.leaves(b)
    assert len(aa) == len(bb)
    max_abs = 0.0
    sq = ref = 0.0
    max_scaled = 0.0
    finite = True
    for x, y in zip(aa, bb):
        x, y = np.asarray(x).astype(float), np.asarray(y).astype(float)
        assert x.shape == y.shape
        same_inf = np.isinf(x) & (x == y)
        x = np.where(same_inf, 0., x); y = np.where(same_inf, 0., y)
        finite &= bool(np.all(np.isfinite(x)) and np.all(np.isfinite(y)))
        d = np.abs(x-y)
        max_abs = max(max_abs, float(d.max(initial=0)))
        max_scaled = max(max_scaled, float((d/(1.+np.abs(x))).max(initial=0)))
        sq += float(np.sum(d*d)); ref += float(np.sum(x*x))
    return dict(max_abs=max_abs, max_scaled=max_scaled, relative_l2=float(np.sqrt(sq / max(ref, 1e-30))), finite=finite)


RESULTS = []
OUTPUT = None
REPEATS = 11


def save():
    if OUTPUT:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(dict(
            jax=jax.__version__, platform=jax.default_backend(),
            devices=[str(d.device_kind) for d in jax.devices()],
            host=platform.platform(), python=platform.python_version(),
            slurm_job=os.environ.get('SLURM_JOB_ID'),
            source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [
                Path(mappo.__file__), Path(fields.__file__), Path(contacts.__file__), Path(__file__)]},
            repeats=REPEATS, results=RESULTS), indent=2))


def compare(name, base, candidate, args, candidate_args=None, *, tolerance=5e-5, check_projection=None):
    candidate_args = args if candidate_args is None else candidate_args
    funcs, compile_s = [], []
    for fn, inp in [(base,args),(candidate,candidate_args)]:
        t = time.perf_counter()
        exe = fn if hasattr(fn, 'runtime_executable') else jax.jit(fn).lower(*inp).compile()
        compile_s.append(None if hasattr(fn, 'runtime_executable') else time.perf_counter()-t)
        for _ in range(3): jax.block_until_ready(exe(*inp))
        funcs.append(exe)
    outputs=(funcs[0](*args), funcs[1](*candidate_args))
    e = error(*(check_projection(o) for o in outputs)) if check_projection else error(*outputs)
    times = [[], []]
    for rep in range(REPEATS):
        for i in ([0,1] if rep%2 == 0 else [1,0]):
            inp = args if i == 0 else candidate_args
            t = time.perf_counter()
            jax.block_until_ready(funcs[i](*inp))
            times[i].append((time.perf_counter()-t)*1e3)
    med = [statistics.median(t) for t in times]
    row = dict(name=name, baseline_ms=med[0], candidate_ms=med[1], speedup=med[0]/med[1],
               samples_ms=times, compile_s=compile_s, error=e,
               tolerance=tolerance, within_tolerance=e['finite'] and e['max_scaled']<tolerance,
               temp_bytes=[f.memory_analysis().temp_size_in_bytes for f in funcs])
    RESULTS.append(row); save()
    print(json.dumps({k:v for k,v in row.items() if k not in ('samples_ms',)}), flush=True)
    return row


def neumann_propagators(shape, diffusion, decay, dt):
    """Same discrete semigroup: exp(dt*D*Ly) F exp(dt*D*Lx), with decay once."""
    _, h, w = shape
    ty, tx, _ = fields.spectral_neumann_coefficients_2d(shape,diffusion,decay,dt)
    ky = 2-2*jnp.cos(jnp.pi*jnp.arange(h,dtype=jnp.float32)/h)
    kx = 2-2*jnp.cos(jnp.pi*jnp.arange(w,dtype=jnp.float32)/w)
    ey = jnp.exp(-dt*(diffusion[:,None]*ky[None,:]+decay[:,None]))
    ex = jnp.exp(-dt*diffusion[:,None]*kx[None,:])
    py = jnp.einsum('yi,cy,yj->cij',ty,ey,ty)
    px = jnp.einsum('xi,cx,xj->cij',tx,ex,tx)
    return py,px


def neumann_apply(f, coeffs):
    py,px = coeffs
    y = jnp.matmul(jnp.matmul(py,f.astype(jnp.float32)),px)
    return jnp.maximum(y,0).astype(f.dtype)


def neumann_fft(f, coeffs):
    from jax.scipy.fft import dctn,idctn
    kernel=coeffs[-1]
    y=idctn(dctn(f.astype(jnp.float32),axes=(-2,-1),norm='ortho')*kernel,
             axes=(-2,-1),norm='ortho')
    return jnp.maximum(y,0).astype(f.dtype)


def field_suite():
    rng=np.random.default_rng(5)
    for e,c,n in [(1,2,32),(16,2,64),(16,2,128),(4,2,256)]:
        f=jnp.asarray(rng.uniform(0,2,(e,c,n,n)).astype('float32'))
        d=jnp.array([.1,3.]); decay=jnp.array([0.,.03]); dt=.2
        coeff=fields.spectral_neumann_coefficients_2d((c,n,n),d,decay,dt)
        propagators=neumann_propagators((c,n,n),d,decay,dt)
        a=jax.vmap(fields.spectral_neumann_decay_2d_with_coefficients,in_axes=(0,None))
        b=jax.vmap(neumann_apply,in_axes=(0,None))
        compare(f'neumann_separable_E{e}_C{c}_N{n}',a,b,(f,coeff),(f,propagators))
        compare(f'neumann_fft_E{e}_C{c}_N{n}',a,jax.vmap(neumann_fft,in_axes=(0,None)),(f,coeff))


def affine_scan(base, weight, mode='assoc'):
    if mode=='assoc':
        def compose(left,right):
            al,bl=left; ar,br=right
            return ar*al,br+ar*bl
        return lax.associative_scan(compose,(weight,base),reverse=True)[1]
    def step(c, xs):
        b,w=xs; out=b+w*c
        return out,out
    return lax.scan(step,jnp.zeros_like(base[0]),(base,weight),reverse=True,
                    unroll=int(mode))[1]


def gae_candidate(r,v,vl,alive,al,li,lil,done,gamma=.99,lam=.95,mode='assoc'):
    nd=jnp.concatenate((alive[1:],al[None]),axis=0).astype(jnp.float32)
    nd*=jnp.concatenate((li[1:],lil[None]),axis=0)==li
    nd*=1.-done[...,None].astype(jnp.float32)
    delta=r+gamma*nd*jnp.concatenate((v[1:],vl[None]),axis=0)-v
    adv=affine_scan(delta,gamma*lam*nd,mode)
    return adv,adv+v


def gae_suite():
    rng=np.random.default_rng(2)
    for t,e,n in [(128,4,32),(128,64,128),(512,16,64)]:
        shape=(t,e,n)
        r,v=[jnp.asarray(rng.normal(size=shape).astype('float32')) for _ in range(2)]
        vl=jnp.asarray(rng.normal(size=(e,n)).astype('float32'))
        alive=jnp.asarray(rng.random(shape)>.05); al=alive[-1]
        li=jnp.asarray(np.cumsum(rng.random(shape)<.03,axis=0),dtype=jnp.int32); lil=li[-1]+1
        done=jnp.asarray(rng.random((t,e))<.01).at[-1].set(True)
        args=(r,v,vl,alive,al,li,lil,done)
        base=lambda *a:mappo.compute_gae_individual(*a,.99,.95)
        for mode in ('1','4','16','assoc'):
            compare(f'gae_{mode}_T{t}_E{e}_N{n}',base,
                    lambda *a:gae_candidate(*a,mode=mode),args)


def contact_suite():
    rng=np.random.default_rng(3)
    for e,n,c in [(16,64,4),(16,128,16),(16,512,16)]:
        vals=jnp.asarray(rng.uniform(size=(e,n,c)).astype('float32'))
        mask=jnp.asarray(rng.random((e,n,n))<.1).at[:,0].set(False)
        def base(v,m):
            idx=jnp.broadcast_to(jnp.arange(n),(n,n))
            return contacts.reduce_neighbors(v,idx,m,'mean')
        def candidate(v,m):
            return (m.astype(v.dtype)@v)/jnp.maximum(m.sum(1,keepdims=True),1)
        compare(f'dense_contacts_E{e}_N{n}_C{c}',jax.vmap(base),jax.vmap(candidate),(vals,mask))


def weighted_dense(cache, values_all, *, start, count):
    values = values_all if values_all.ndim == 2 else values_all[:,None]
    w=jnp.where(cache.geometry_mask[start:start+count],cache.geometry_weight[start:start+count],0).astype(values.dtype)
    return w@values,w.sum(axis=1,keepdims=True)


def weighted_suite():
    from types import SimpleNamespace
    from biomarl.envs.adapter import marl_env as adapter
    rng=np.random.default_rng(12)
    for e,n,c in [(16,64,4),(16,128,16),(16,512,16)]:
        vals=jnp.asarray(rng.uniform(size=(e,n,c)).astype('float32'))
        mask=jnp.asarray(rng.random((e,n,n))<.1).at[:,0].set(False)
        w=jnp.asarray(rng.uniform(size=(e,n,n)).astype('float32'))
        def call(fn,v,m,w):
            cache=SimpleNamespace(geometry_idx=jnp.broadcast_to(jnp.arange(n),(n,n)),geometry_mask=m,geometry_weight=w)
            return fn(cache,v,start=0,count=n)
        compare(f'weighted_contacts_E{e}_N{n}_C{c}',
                jax.vmap(lambda v,m,w:call(adapter._geometry_weighted_exposure_sum_and_weight,v,m,w)),
                jax.vmap(lambda v,m,w:call(weighted_dense,v,m,w)),(vals,mask,w))


def environment_suite():
    from biomarl.perf.benchmarks import _build_experiment_cfg
    from biomarl.envs.adapter import marl_env as adapter
    for n in (64,128):
        cfg=_build_experiment_cfg(2,32)
        cfg.world.grid=[n,n]; cfg.world.boundary='reflect'
        cfg.world.field_solver.method='spectral_neumann'
        env=adapter.BioMAREnv(cfg)
        state=jax.vmap(lambda k:env.reset(k)[1])(jax.random.split(jax.random.PRNGKey(12),16))
        # Nonzero spatial signal; do not benchmark a zero-field fixed point.
        f=jax.random.uniform(jax.random.PRNGKey(4),state.fields.shape)
        state=state.replace(fields=f)
        state=jax.vmap(env.rebuild_step_cache)(state)
        acts={t:jnp.full((16,ts.N,sum(ts.action_dims.values())),.05,jnp.float32) for t,ts in env.type_static.items()}
        def chain(s,a):
            def step(s,_):
                return jax.vmap(env.step_core_trusted)(s,a),None
            out=lax.scan(step,s,None,length=16)[0]
            return out,jax.vmap(env._observe_pack)(out)
        baseline=jax.jit(chain).lower(state,acts).compile()
        old=adapter.spectral_neumann_decay_2d_with_coefficients
        payload,decay=env._field_solver_precomputed
        env._field_solver_precomputed=(neumann_propagators(state.fields.shape[1:],env.world_static.diffusion_internal,env.world_static.decay,env._field_solver_dt),decay)
        adapter.spectral_neumann_decay_2d_with_coefficients=neumann_apply
        try:
            candidate=jax.jit(lambda s,a:chain(s,a)).lower(state,acts).compile()
        finally:
            adapter.spectral_neumann_decay_2d_with_coefficients=old
        compare(f'env_neumann_16steps_E16_N{n}_2x32agents',baseline,candidate,(state,acts))


def life_gae_candidate(mode='assoc'):
    # Keep every boundary/fallback/diagnostic from production, replace only recurrence.
    source=inspect.getsource(mappo.compute_life_safe_agent_gae)
    start=source.index('    _, gae_outputs = lax.scan(')
    end=source.index('    individual_advantages =',start)
    source=source[:start]+f'    gae_outputs = affine_scan(scan_bases, scan_weights * scan_discount, mode={mode!r})\n'+source[end:]
    ns=dict(vars(mappo));ns['affine_scan']=affine_scan
    exec(source,ns)
    return ns['compute_life_safe_agent_gae']


def life_suite():
    rng=np.random.default_rng(91)
    for t,e,n in [(192,64,36),(256,64,128),(512,64,72)]:
        shape=(t,e,n)
        rand=lambda shape:jnp.asarray(rng.normal(size=shape).astype('float32'))
        alive=jnp.asarray(rng.random(shape)>.1)
        li=jnp.asarray(np.cumsum(rng.random(shape)<.02,axis=0),dtype=jnp.int32)
        done=jnp.asarray(rng.random((t,e))<.01).at[-1].set(True)
        args=(rand(shape),rand(shape),rand((e,n)),alive,alive[-1],li,li[-1]+1,
              rand((t,e)),rand(shape),rand((e,n)),rand((t,e)),rand((e,)),rand((t,e)),done,.9,.9,.95)
        for mode in ('16','assoc'):
            compare(f'life_gae_{mode}_T{t}_E{e}_N{n}',mappo.compute_life_safe_agent_gae,life_gae_candidate(mode),args)



def optimizer_suite():
    import optax
    rng=np.random.default_rng(39)
    for width in (32,128):
        params={str(i):jnp.asarray(rng.normal(size=shape).astype('float32')) for i,shape in enumerate([(18,width),(width,),(width,width),(width,),(width,16),(16,)]*3)}
        grads=jax.tree.map(lambda x:jnp.sin(x)*.2,params)
        labels={k:['actor','critic_individual','critic_global_agent'][int(k)//6] for k in params}
        tx0=optax.chain(optax.clip_by_global_norm(.5),optax.scale_by_adam())
        tx1=optax.flatten(optax.chain(optax.clip_by_global_norm(.5),optax.scale_by_adam()))
        base=optax.multi_transform({k:tx0 for k in set(labels.values())},labels)
        cand=optax.multi_transform({k:tx1 for k in set(labels.values())},labels)
        # Nonzero initialized moments, with updated gradients on each iteration.
        def advance(tx,p,g):
            def step(c,i):
                p,state=c
                update,state=tx.update(jax.tree.map(lambda v:v*(1+i*.001),g),state,p)
                p=optax.apply_updates(p,jax.tree.map(lambda u:-.0005*u,update))
                return (p,state),None
            return lax.scan(step,(p,tx.init(p)),jnp.arange(64))[0][0]
        compare(f'flatten_adam_64steps_width{width}',lambda p,g:advance(base,p,g),lambda p,g:advance(cand,p,g),(params,grads))



def wrap_propagators(shape,diffusion,decay,dt):
    _,h,w=shape
    def axis(n,decay):
        k=fields.spectral_wrap_kernel_1d((len(diffusion),n),diffusion,decay,dt)
        impulse=jnp.fft.irfft(k,n=n,axis=-1)
        idx=(jnp.arange(n)[:,None]-jnp.arange(n)[None,:])%n
        return impulse[:,idx]
    return axis(h,decay),axis(w,jnp.zeros_like(decay))


def separable_highest(f,coeffs):
    py,px=coeffs
    y=jnp.matmul(jnp.matmul(py,f.astype(jnp.float32),precision=lax.Precision.HIGHEST),px,precision=lax.Precision.HIGHEST)
    return jnp.maximum(y,0).astype(f.dtype)


def wrap_suite():
    rng=np.random.default_rng(51)
    for e,c,n in [(1,4,64),(64,4,64),(16,4,128)]:
        f=jnp.asarray(rng.uniform(0,2,(e,c,n,n)).astype('float32'))
        d=jnp.array([.02,.02,.2,.2])*(64/10)**2
        decay=jnp.array([.2,.02,.2,.02]);dt=1.
        old=fields.spectral_wrap_kernel_2d((c,n,n),d,decay,dt)
        new=wrap_propagators((c,n,n),d,decay,dt)
        compare(f'wrap_separable_E{e}_C{c}_N{n}',
                jax.vmap(fields.spectral_wrap_decay_2d_with_kernel,in_axes=(0,None)),
                jax.vmap(separable_highest,in_axes=(0,None)),(f,old),(f,new))


def main():
    global OUTPUT,REPEATS
    p=argparse.ArgumentParser(); p.add_argument('--suite',default='all'); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=11); p.add_argument('--require-backend',default=None)
    a=p.parse_args(); OUTPUT=a.output; REPEATS=a.repeats
    if a.require_backend: assert jax.default_backend()==a.require_backend
    suites={'fields':field_suite,'gae':gae_suite,'contacts':contact_suite,'environment':environment_suite,'weighted':weighted_suite,'life':life_suite,'optimizer':optimizer_suite,'wrap':wrap_suite}
    for name in suites if a.suite=='all' else a.suite.split(','):
        suites[name]()
    save()


if __name__=='__main__': main()
