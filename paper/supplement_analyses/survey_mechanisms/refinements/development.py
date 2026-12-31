# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Local developmental laws. Concentrations, gradients and rates use native units."""
from functools import partial
import jax
import jax.numpy as jnp
from jax.nn import sigmoid


def empty(obs):
    surface = jnp.zeros((len(obs), 2), dtype=obs.dtype)
    soluble = jnp.zeros((len(obs), 4), dtype=obs.dtype)
    return dict(surf_prod=surface, surf_decay=surface, sec_prod=soluble,
                sec_decay=soluble, sec_release=soluble)


def axis(t, obs, tf, rec, key, *, competition, gate):
    b, a, c, d = (obs[:, i] for i in (1, 2, 4, 5))
    # Short-range return and intermediate-range recruitment compete against a
    # slowly accumulating pool shared over a much larger part of the sheet.
    early = jnp.exp(-d)
    trigger = .45 * a + c - competition * d - .35 - gate * b * early
    active = sigmoid(4 * trigger)
    prod_key, marker_key = jax.random.split(key)
    noise = jax.random.uniform(prod_key, a.shape)
    source = .025 + .38 * active + .12 * early * noise
    marker = (.1 + .7 * jax.random.uniform(marker_key, a.shape)) * early
    out = empty(obs)
    out["surf_prod"] = out["surf_prod"].at[:, 1].set(marker)
    out["surf_decay"] = out["surf_decay"].at[:, 1].set(.75)
    out["sec_prod"] = jnp.stack((source, 0*a, .32*active, .02+.30*active), axis=1)
    out["sec_release"] = jnp.ones_like(out["sec_prod"])
    return out


def mutual(t, obs, tf, rec, key, *, d_threshold):
    b, a, c, d = (obs[:, i] for i in (1, 2, 4, 5))
    # Competing high-A and high-D sources. C from the high-A side recruits
    # its neighbors. D switches on locally unless A is already abundant.
    young = jnp.exp(-d/.7)
    k1, k2 = jax.random.split(key)
    marker = jax.random.uniform(k1, a.shape)
    seed = jax.random.uniform(k2, a.shape)
    a_on = sigmoid(3*(.35*a + c - .65*d - .3 - young*b + young*(seed-.5)))
    d_on = sigmoid(3*(d + d_threshold - .9*a))
    out = empty(obs)
    out["surf_prod"] = out["surf_prod"].at[:,1].set(young*marker*.5)
    out["surf_decay"] = out["surf_decay"].at[:,1].set(1.)
    out["sec_prod"] = jnp.stack((.035+.45*a_on, 0*a, .35*a_on, .012+.26*d_on),axis=1)
    out["sec_release"] = jnp.ones_like(out["sec_prod"])
    return out


def majority(t, obs, tf, rec, key, *, competition, handoff=False):
    # Complementary markers put the local vote on a common scale at an edge
    # and in the interior. D exports the active fraction across the sheet.
    ca, cb, a, _, _, d = obs.T
    vote = (ca-cb) / jnp.maximum(ca+cb, 1.e-5)
    # Zero-input start samples the first local sources independently.
    noise = jax.random.normal(key, a.shape)
    blank = (ca+cb == 0) & (a == 0)
    active = sigmoid(4*(vote + .18*jnp.tanh((a-3.)/2)
                        - competition*(d-2.5) + .08*noise))
    if handoff:
        mature = 1-jnp.exp(-d/1.5)
        # Contact creates the first domains. Increasing D makes relative
        # soluble activation carry their memory at later times.
        relative = a - (competition*d + .7)
        active = sigmoid(4*((1-.7*mature)*vote + mature*.6*relative + .12*noise))
    active = jnp.where(blank, sigmoid(2*noise), active)
    out = empty(obs)
    out["surf_prod"] = jnp.stack((active, 1-active),axis=1)
    out["surf_decay"] = jnp.ones_like(out["surf_prod"])
    out["sec_prod"] = jnp.stack((.04+.36*active, 0*a, 0*a, .14*active),axis=1)
    out["sec_release"] = jnp.ones_like(out["sec_prod"])
    return out


def substrate(t, obs, tf, rec, key, *, threshold):
    ca, cb, a, _, _, d = obs.T
    noise = jax.random.normal(key, a.shape)
    vote = (ca-cb)/jnp.maximum(ca+cb, 1.e-6)
    # D produced in low-A neighborhoods permits recruitment. A-rich domains
    # export less D and thus limit the advance of their own boundary.
    expected = 2.4
    mature = 1 - jnp.exp(-d/1.5)
    trigger = vote + mature*(.42*(a-3.5) + .65*(d-expected) - threshold)
    active = sigmoid(3*(trigger + .20*noise))
    active = jnp.where((ca+cb==0)&(a==0),sigmoid(2*noise),active)
    out = empty(obs)
    out["surf_prod"] = jnp.stack((active,1-active),axis=1)
    out["surf_decay"] = jnp.ones_like(out["surf_prod"])
    out["sec_prod"] = jnp.stack((.025+.38*active, 0*a, 0*a, .006+.15*(1-active)),axis=1)
    out["sec_release"] = jnp.ones_like(out["sec_prod"])
    return out


def front(t, obs, tf, rec, key, *, inhibition):
    _, b, a, _, c, d = obs.T
    k1, k2 = jax.random.split(key)
    # Rare, independent A bursts in a chemically quiet sheet start competing
    # domains. The local success of a burst depends on contact and its neighbors.
    burst = jax.random.bernoulli(k1, .025, a.shape) * jnp.exp(-d)
    marker = jax.random.uniform(k2, a.shape) * jnp.exp(-d)
    active = sigmoid(6*(.8*a + c - inhibition*d - .9 - b*jnp.exp(-d)))
    active = jnp.maximum(active, burst)
    out = empty(obs)
    out["surf_prod"] = out["surf_prod"].at[:,1].set(marker*.5)
    out["surf_decay"] = out["surf_decay"].at[:,1].set(1.)
    out["sec_prod"] = jnp.stack((.004+.45*active, 0*a, .65*active, .36*active),axis=1)
    out["sec_release"] = jnp.ones_like(out["sec_prod"])
    return out


def latch(t, obs, tf, rec, key, *, midpoint):
    ca, cb, a, _, c, d = obs.T
    k1, k2 = jax.random.split(key)
    vote = (ca-cb)/jnp.maximum(ca+cb, 1.e-6)
    # C reports tissue density and source maturation. A rises relative to
    # this locally available background in a self-reinforcing domain.
    mature = c*c/(c*c+.8**2)
    drive = (1-mature)*vote + mature*(a/(c+.05) - midpoint)
    active = sigmoid(7*(drive+.09*jax.random.normal(k1,a.shape)))
    first = (ca+cb+c == 0)
    packet = sigmoid(3*jax.random.normal(k1,a.shape))
    mark = jnp.where(first,sigmoid(3*jax.random.normal(k2,a.shape)),active)
    active = jnp.where(first,packet,active)
    out = empty(obs)
    out["surf_prod"] = jnp.stack((mark,1-mark),axis=1)
    out["surf_decay"] = jnp.ones_like(out["surf_prod"])
    out["sec_prod"] = jnp.stack((.025+.38*active, 0*a, .40+0*a, 0*a),axis=1)
    out["sec_release"] = jnp.ones_like(out["sec_prod"])
    return out


def contrast(t, obs, tf, rec, key, *, inhibition):
    _, b, a, _, c, d = obs.T
    k1, k2 = jax.random.split(key)
    early = jnp.exp(-d)
    # Both fields are released by the active sources and turn over at .2/h.
    drive = a - inhibition*c - .5*b*early
    source = .025 + .40*sigmoid(1.6*drive + (.12+early)*jax.random.normal(k1,a.shape))
    out = empty(obs)
    out["surf_prod"] = out["surf_prod"].at[:,1].set(.5*jax.random.uniform(k2,a.shape)*early)
    out["surf_decay"] = out["surf_decay"].at[:,1].set(1.)
    out["sec_prod"] = jnp.stack((source, 0*a, source, .10+0*a),axis=1)
    out["sec_release"] = jnp.ones_like(out["sec_prod"])
    return out


def coupled(t, obs, tf, rec, key, *, weight, contact, gain=1.15):
    ca, cb, a, _, c, d = obs.T
    k1, k2 = jax.random.split(key)
    vote = (ca-cb)/jnp.maximum(ca+cb,1.e-6)
    # Sending the same amount of A and C compares a near and a broad field
    # without an exogenous threshold or slow inhibitor accumulation.
    young = jnp.exp(-d)
    delta = a-weight*c + contact*.18*vote
    phase = sigmoid(gain*delta + (.28+young)*jax.random.normal(k1,a.shape))
    mark = jnp.where(ca+cb>0,phase,sigmoid(2*jax.random.normal(k2,a.shape)))
    q = .02+.36*phase
    out = empty(obs)
    out["surf_prod"] = jnp.stack((mark,1-mark),axis=1)
    out["surf_decay"] = jnp.ones_like(out["surf_prod"])
    out["sec_prod"] = jnp.stack((q,0*a,q,.12+0*a),axis=1)
    out["sec_release"] = jnp.ones_like(out["sec_prod"])
    return out


def organizer(t, obs, tf, rec, key, *, protection, slope_scale, net=None, half=.10, claim=.008):
    d, slope = obs[:, 5], obs[:, 11]
    out = empty(obs)
    # Clearance by surrounding cells localizes the signal to an occupied niche.
    source = .48 if t == "B" else .005
    out["sec_prod"] = out["sec_prod"].at[:, 3].set(source)
    out["sec_release"] = out["sec_release"].at[:, 3].set(.8)
    out["field_endocytosis"] = jnp.zeros_like(out["sec_prod"]).at[:, 3].set(.48 if net is None else (.48-net if t=="B" else .02))
    if t == "A":
        turn = claim / (1 + (d/half)**3)
    else:
        # A mature organizer is near the peak of its own deposit. A new
        # organizer on the flank of an older source sees a larger fractional slope.
        tilt = slope / (1 + protection*d)
        turn = .014 + .55 * sigmoid((tilt - slope_scale)/(.18*slope_scale))
    out["p_differentiate"] = jnp.stack((1-turn, turn), axis=1)
    return out


def wave(t, obs, tf, rec, key, *, relay_gain):
    from feedback.wave_clock import traveling
    # The short-range relay contributes to the directional cue read at both
    # store gates. Preserve the existing C-mediated supply response.
    composite = obs.at[:, 16:18].add(relay_gain * obs[:, 7:9])
    return traveling(composite, key)


def build(case, arm):
    if case == "009":
        if arm.startswith(("license","induction")):
            def licensed(t,obs,tf,rec,key):
                a,d=obs[:,2],obs[:,5]
                out=coupled(t,obs,tf,rec,key,weight=1.9,contact=14.,gain=.8)
                threshold=.5 if arm.startswith("induction") else float(arm[7:])
                active=sigmoid(10*(d-threshold))
                # A nascent field can seed D. Once A has built up, only
                # D-positive feedback sustains the permissive high-D state.
                dprod=.001+.48*sigmoid(6*(.55-a))+.35*active
                out["sec_prod"]=out["sec_prod"].at[:,3].set(dprod)
                out["sec_decay"]=out["sec_decay"].at[:,3].set(1.)
                if arm.startswith("induction"):
                    active=active+(1-active)*jnp.exp(-a/float(arm[9:]))
                for i in (0,2):
                    q=out["sec_prod"][:,i]
                    out["sec_prod"]=out["sec_prod"].at[:,i].set(.14+(q-.14)*(.25+.75*active))
                return out
            return licensed
        if arm.startswith("coupled"):
            w,h,*gain=map(float,arm[7:].split("_"))
            return partial(coupled, weight=w, contact=h, gain=gain[0] if gain else 1.15)
        if arm.startswith("contrast"):
            return partial(contrast, inhibition=float(arm[8:]))
        if arm.startswith("latch"):
            return partial(latch, midpoint=float(arm[5:]))
        if arm.startswith("front"):
            return partial(front, inhibition=float(arm[5:]))
        if arm.startswith("substrate"):
            return partial(substrate, threshold=float(arm[9:]))
        if arm.startswith("transfer"):
            return partial(majority, competition=float(arm[8:]), handoff=True)
        if arm.startswith("vote"):
            return partial(majority, competition=float(arm[4:]))
        if arm.startswith("mutual"):
            return partial(mutual, d_threshold=float(arm[6:]))
        weight, gate = {"narrow":(.22, 1.), "balanced":(.4, 1.), "broad":(.65, 1.)}[arm]
        return partial(axis, competition=weight, gate=gate)
    if case == "014":
        if arm.startswith("claim"):
            return partial(organizer, protection=3., slope_scale=.03, net=.46, half=.14, claim=float(arm[5:]))
        if arm.startswith("net"):
            return partial(organizer, protection=3., slope_scale=.030, net=float(arm[3:]))
        protection, scale = {"absolute":(0., .06), "tilt":(3., .030), "steep":(3., .045)}[arm]
        return partial(organizer, protection=protection, slope_scale=scale)
    if arm.startswith("startup"):
        def startup(t, obs, tf, rec, key):
            asym, prime=map(float,arm[7:].split("_"))
            a,c,d=obs[:,6],obs[:,12],obs[:,15]
            effective=a+75*jnp.maximum(c-.84,0)
            g=.556*obs[:,17]-.831*obs[:,16]
            h=(effective-5)/6.5
            young=prime/(1+(d/2.)**4)
            source=sigmoid(6*((1+asym)*g-h+.3))*(1-.84*young)
            release=sigmoid(4*((1-asym)*g+h-.05))
            c_open=sigmoid(1.1*(4.7-a))
            d_open=sigmoid(2.5*(effective-6))
            d_open+=young*(1-d_open)*jax.random.uniform(key,a.shape)
            out=empty(obs)
            zero=jnp.zeros_like(a)
            out["sec_prod"]=jnp.stack((source,zero,.24*(.75+.5*c_open),.43+.30*young),axis=1)
            out["sec_decay"]=jnp.stack((.002+zero,zero,.2+zero,.08+zero),axis=1)
            out["sec_release"]=jnp.stack((release,zero,c_open,d_open),axis=1)
            out["field_endocytosis"]=jnp.stack((zero,zero,.008+zero,.04*sigmoid(2*(d-7.2))),axis=1)
            return out
        return startup
    if arm.startswith("perceived"):
        def perceived(t, obs, tf, rec, key):
            threshold,gain=map(float,arm[9:].split("_"))
            a,c,d=obs[:,6],obs[:,12],obs[:,15]
            effective=a+gain*jnp.maximum(c-threshold,0)
            g=.556*obs[:,17]-.831*obs[:,16]
            h=(effective-5)/6.5
            source=sigmoid(6*(g-h+.3))
            release=sigmoid(4*(g+h-.05))
            c_open=sigmoid(1.1*(4.7-a))
            d_open=sigmoid(2.5*(effective-6))
            out=empty(obs)
            zero=jnp.zeros_like(a)
            out["sec_prod"]=jnp.stack((source,zero,.24*(.75+.5*c_open),.43+zero),axis=1)
            out["sec_decay"]=jnp.stack((.002+zero,zero,.2+zero,.08+zero),axis=1)
            out["sec_release"]=jnp.stack((release,zero,c_open,d_open),axis=1)
            out["field_endocytosis"]=jnp.stack((zero,zero,.008+zero,.04*sigmoid(2*(d-7.2))),axis=1)
            return out
        return perceived
    if arm.startswith("switch"):
        def switch(t, obs, tf, rec, key):
            threshold,gain,prime=map(float,arm[6:].split("_"))
            a,c,d=obs[:,6],obs[:,12],obs[:,15]
            g=.556*obs[:,17]-.831*obs[:,16]
            load=(a-5)/6.5
            source=sigmoid(6*(g-load+.3))
            release=sigmoid(4*(g+load-.05))
            c_open=sigmoid(1.1*(4.7-a))
            d_open=sigmoid(2.5*(a-6+gain*jnp.maximum(c-threshold,0)))
            young=jnp.exp(-d/1.8)*prime
            d_open=d_open+(1-d_open)*young*jax.random.uniform(key,d.shape)
            out=empty(obs)
            zero=jnp.zeros_like(a)
            out["sec_prod"]=jnp.stack((source,zero,.24*(.75+.5*c_open),.43+0*a),axis=1)
            out["sec_decay"]=jnp.stack((.002+0*a,zero,.2+0*a,.08+0*a),axis=1)
            out["sec_release"]=jnp.stack((release,zero,c_open,d_open),axis=1)
            out["field_endocytosis"]=jnp.stack((zero,zero,.008+0*a,.04*sigmoid(2*(d-7.2))),axis=1)
            return out
        return switch
    if arm.startswith("onset"):
        from feedback.wave_clock import traveling
        def onset(t,obs,tf,rec,key):
            half,asym=map(float,arm[5:].split("_"))
            d=obs[:,15]
            immature=1/(1+(d/half)**4)
            out=traveling(obs.at[:,16:18].multiply(1+asym),key)
            discharge=traveling(obs.at[:,16:18].multiply(1-asym),key)
            out["sec_release"]=discharge["sec_release"]
            noise=jax.random.uniform(key,d.shape)
            # D packets recruit A production before the mature oscillation.
            out["sec_prod"]=out["sec_prod"].at[:,0].multiply(1-.84*immature)
            out["sec_prod"]=out["sec_prod"].at[:,3].add(.30*immature)
            old=out["sec_release"][:,3]
            out["sec_release"]=out["sec_release"].at[:,3].set(old+immature*noise*(1-old))
            return out
        return onset
    if arm.startswith("gates"):
        from feedback.wave_clock import traveling
        def gates(t,obs,tf,rec,key):
            gp,gr=map(float,arm[5:].split("_"))
            output=traveling(obs.at[:,16:18].multiply(gp),key)
            release=traveling(obs.at[:,16:18].multiply(gr),key)
            output["sec_release"]=release["sec_release"]
            return output
        return gates
    if arm.startswith("phase"):
        from feedback.wave_clock import traveling
        def phase(t,obs,tf,rec,key):
            amount=float(arm[5:])
            shift=amount*jnp.tanh(obs[:,15]-7)
            projected=obs.at[:,17].add(shift/.556)
            return traveling(projected,key)
        return phase
    if arm.startswith("primed"):
        from feedback.wave_clock import traveling
        def primed(t,obs,tf,rec,key):
            recruit,ignite=map(float,arm[6:].split("_"))
            a,c,d = obs[:,6],obs[:,12],obs[:,15]
            # At low supply C accumulates. It lowers the A level needed to
            # discharge D. In newly initialized tissue basal D packets prime
            # intercellular coupling before an A pulse has crossed threshold.
            out=traveling(obs,key,a_turnover=1.,d_turnover=1.,d_source=.43,
                         d_threshold=6., d_to_export=0., sensitization=0.,
                         c_to_export=recruit, c_to_a=1., d_coupling=0., c_trigger=.76)
            young=jnp.exp(-d/1.8)
            noise=jax.random.uniform(key,a.shape)
            r=out["sec_release"][:,3]
            out["sec_release"]=out["sec_release"].at[:,3].set(r+ignite*young*noise*(1-r))
            return out
        return primed
    if arm.startswith("exchange"):
        from feedback.wave_clock import traveling
        def exchange(t, obs, tf, rec, key):
            strength=float(arm[8:])
            # Higher uptake shortens extracellular memory. Replace the mean
            # loss through D synthesis so the alternating component is tested.
            out=traveling(obs,key,d_source=.46+7*strength)
            out["field_endocytosis"]=out["field_endocytosis"].at[:,3].add(strength)
            return out
        return exchange
    if arm.startswith("burst"):
        from feedback.wave_clock import traveling
        def burst(t, obs, tf, rec, key):
            # Rare, cell-local D discharge seeds phase during the D-poor start.
            out=traveling(obs,key)
            prob,turn=map(float,arm[5:].split("_"))
            hit=jax.random.bernoulli(key, prob, (len(obs),))
            low=sigmoid(2*(6.-obs[:,15]))
            new=out["sec_release"][:,3]
            out["sec_release"]=out["sec_release"].at[:,3].set(new + hit*low*(1-new))
            out["sec_prod"]=out["sec_prod"].at[:,3].add(turn*low)
            return out
        return burst
    if arm.startswith("ahead"):
        from feedback.wave_clock import traveling
        def anticipate(t, obs, tf, rec, key):
            out=traveling(obs,key)
            length=float(arm[5:])
            projected=.556*obs[:,8]-.831*obs[:,7]
            shifted=obs.at[:,6].add(length*projected)
            ahead=traveling(shifted,key)
            out["sec_release"]=out["sec_release"].at[:,3].set(ahead["sec_release"][:,3])
            return out
        return anticipate
    if arm.startswith("reserve"):
        from feedback.wave_clock import traveling
        def reserve(t,obs,tf,rec,key):
            level=float(arm[7:])
            return traveling(obs,key,a_turnover=1.,d_turnover=1.,d_source=.43,
                             d_threshold=6., d_to_export=0., sensitization=0.,
                             d_coupling=0., c_trigger=level)
        return reserve
    if arm.startswith("pulse"):
        from feedback.wave_clock import traveling
        def pulse(t,obs,tf,rec,key):
            threshold, gain=map(float,arm[5:].split("_"))
            out=traveling(obs,key,a_turnover=1.,d_turnover=1.,d_source=.43,
                         d_threshold=threshold, d_to_export=0., sensitization=0.,
                         c_to_export=4., c_to_a=gain)
            return out
        return pulse
    if arm.startswith("relative") or arm.startswith("bounded"):
        from feedback.wave_clock import traveling
        def relative(t,obs,tf,rec,key):
            slope=.556*obs[:,17]-.831*obs[:,16]
            if arm.startswith("relative"):
                scale=float(arm[8:])
                gain=(7.+scale)/(obs[:,15]+scale)
            else:
                scale=float(arm[7:])
                gain=1./jnp.sqrt(scale**2+slope**2)
            return traveling(obs.at[:,16:18].multiply(gain[:,None]),key)
        return relative
    if arm.startswith("preload"):
        from feedback.wave_clock import traveling
        def prime(t, obs, tf, rec, key):
            out = traveling(obs, key)
            low = sigmoid(2*(5-obs[:,15]))
            random = jax.random.uniform(key, low.shape)
            weight = float(arm[7:])*low
            for head, requested in [("sec_prod", .85), ("sec_release", random)]:
                old = out[head][:,3]
                out[head] = out[head].at[:,3].set(old + weight*(requested-old))
            return out
        return prime
    if arm.startswith("retime"):
        from feedback.wave_clock import traveling
        def retime(t, obs, tf, rec, key):
            out = traveling(obs, key, a_turnover=float(arm[6:]))
            out["field_endocytosis"] = out["field_endocytosis"].at[:,3].multiply(2.)
            return out
        return retime
    if arm.startswith("sink"):
        from feedback.wave_clock import traveling
        def clearance(t, obs, tf, rec, key):
            out = traveling(obs, key)
            d = obs[:,15]
            out["field_endocytosis"] = out["field_endocytosis"].at[:,3].set(float(arm[4:])*sigmoid(2*(d-7.2)))
            return out
        return clearance
    if arm.startswith("scatter"):
        from feedback.wave_clock import traveling
        def noisy(t, obs, tf, rec, key):
            # Stochastic intracellular release seeds local phase differences.
            out = traveling(obs, key)
            r = out["sec_release"][:,0]/.86
            log_odds = jnp.log(jnp.clip(r,1.e-6,1))-jnp.log(jnp.clip(1-r,1.e-6,1))
            r = .86*sigmoid(log_odds+float(arm[7:])*jax.random.normal(key,r.shape))
            out["sec_release"] = out["sec_release"].at[:,0].set(r)
            return out
        return noisy
    if arm.startswith("release"):
        from feedback.wave_clock import traveling
        def faster(t, obs, tf, rec, key):
            return traveling(obs, key, d_turnover=float(arm[7:]))
        return faster
    gain = {"opposed":-.20, "aligned":.20, "weak":.08, "negative":-.08}[arm]
    return partial(wave, relay_gain=gain)
