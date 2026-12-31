# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build the survey configuration comparison and one task card per Figure 4 task, at print size.

The tasks and their order are the reading order of Figure 4 (FIGURE_ROWS in survey_mechanisms/atlas.py).
"""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import string
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from biomarl.viz import plotting, task_diagram as d

OUT = Path(__file__).resolve().parent
GRID = OUT.parent / "survey_task_grid"
sys.path[:0] = [str(GRID / "configuration_diagrams"), str(GRID), str(OUT.parent / "survey_mechanisms")]
import draw_survey as original
from atlas import FIGURE_ROWS, printed
from generate_time_layouts import progression_source
import rollout_store as store
from survey_panels import PANELS

PANEL = OUT / "panels"
SIG = tuple(d.SIGNALS)
STEM = "s_survey_configs"
WIDTH = 540
OVERVIEW = {"A": (0, 348), "B": (348, WIDTH)}
CUES = {"time_signal": "Uniform steps", "constant_linear_gradient": "Steady gradient",
        "transient_linear_gradient": "Transient gradient",
        "teloscope.signal-relay.border_pulses_v1": "Border pulses"}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    manifest = progression_source(read(GRID / "survey_task_grid_centered.json"))
    order = [k for row in FIGURE_ROWS for k in row if k]
    by_id = {r["survey"]: r for r in manifest["panels"] if not r.get("placeholder") and r["survey"] in order}
    aliases = read(GRID / "progression_frames.json")
    assert len(set(order)) == len(order) and set(order) == set(by_id) <= set(PANELS)
    families = {k: printed(f) for f in manifest["settings"]["categories"] for k in f["members"]}
    data = []
    for key in order:
        r = by_id[key]
        artifact = store.run_folder(r["selection"]["local_artifact"])
        expected = r["rollout_provenance"]["identity"]["files"]
        config, train = (artifact / "configs" / name for name in ("experiment.json", "training.json"))
        metadata = artifact / "metadata.json"
        for path in (config, train, metadata):
            if store.saved_sha256(path, artifact) != expected[path.relative_to(artifact).as_posix()]:
                raise ValueError(f"{key} {path.name} differs from the Figure 4 checkpoint")
        c = read(config)
        t, meta = read(train), read(metadata)
        run = t["wandb_config"]["run"]
        if not (t["seed"] == run["seed"] == r["selection"]["training_seed"]
                and run["steps"] == meta["training"]["num_updates"] == meta["checkpoint"]["step"]
                and meta["training"]["config"] == t):
            raise ValueError(f"{key} training configuration differs from its checkpoint receipt")
        # The resolved optimizer configuration also contains logging paths and host metadata.
        # Keep the learning parameters and normalization defaults in the portable register.
        learning_keys = """
            algorithm seed num_envs horizon epochs minibatch_size learning_rate learning_rate_schedule
            entropy_coef entropy_coef_schedule gamma global_return_gamma lam clip_eps max_grad_norm
            target_kl value_coef value_clip_eps c_I c_G value_clip_eps_individual value_clip_eps_global
            use_value_normalization value_norm_algorithm value_norm_beta value_norm_epsilon
            value_norm_min_variance value_norm_per_element_update normalize_advantages
            normalize_advantages_global normalize_advantages_individual actor_advantage_mode
            global_credit_mode use_two_stream_rewards wG wG_schedule global_critic_hidden
            agent_global_critic_hidden agent_global_critic_input_profile individual_critic_input_profile
            deterministic_birth_death reset_zero mask_alive terminate_dead policy_compute_dtype
            policy_dot_precision
        """.split()
        training = dict(updates=meta["checkpoint"]["step"], optimizer="Adam", policy=meta["extra"]["policy"],
                        trainable_types=[name for name, cell in c["types"].items() if cell["trainable"]],
                        type_policy_overrides={name: cell["policy"] for name, cell in c["types"].items()
                                               if cell["trainable"] and cell["policy"]},
                        global_credit=meta["trainer"]["global_credit"],
                        parameters={k: t[k] for k in sorted(learning_keys)})
        assert set(SIG) <= c["world"]["fields"].keys()
        assert c["time"] == {"step_duration": 1, "step_unit": "hour"}
        start = {}
        provenance = dict(survey=key, artifact=artifact.relative_to(store.REPO).as_posix(), seed=r["selection"]["training_seed"],
                          experiment_sha256=store.saved_sha256(config, artifact),
                          training_sha256=store.saved_sha256(train, artifact),
                          metadata_sha256=store.saved_sha256(metadata, artifact), training=training)
        if key not in original.DYNAMIC:
            rollout = store.rollout(r.get("rollout_cache", GRID/"cache/rollouts") / Path(r["frame_provenance"]["rollout"]).name)
            if store.rollout_sha256(rollout) != r["rollout_provenance"]["npz_sha256"]:
                raise ValueError(f"Rollout hash differs for {key}")
            provenance.update(reset_rollout=rollout.relative_to(store.REPO).as_posix(), rollout_sha256=store.rollout_sha256(rollout))
            with np.load(rollout) as archive:
                for name in c["types"]:
                    alive = archive[f"populations/{name}/alive"][0].astype(bool)
                    start[name] = archive[f"populations/{name}/pos"][0][alive]
        terms = c["rewards"]["terms"]
        assert {t["scope"] for t in terms.values()} == ({"global","individual"} if PANELS[key].individual else {"global"})
        p = PANELS[key]
        if key == "014":
            assert set(terms) == {"local_shaping","per_annulus_persistence"}
            sched = terms["local_shaping"]["weight_schedule"]
            assert (sched["kind"],sched["start"],sched["end"],sched["steps"]) == ("linear",1,0,512)
            p = replace(p, reward=r"P+wQ", definitions="P averages persistence of a single organizer per ring. Q gives local credit for sparse, retained organizers. Its weight falls from 1 to 0 over 512 updates.")
        fns = c["exogenous"]["functions"]
        assert len(fns) <= 1
        cue = CUES[fns[0]["name"]] if fns else "—"
        data.append(dict(id=key,title=aliases[key].get("label",r["label"]),family=families[key],
                         cfg=c, panel=p, start=start,
                         cue=cue, provenance=provenance))
    return data


def expressed(t):
    fixed = (t.get("static_actions") or {}).get("surface_prod", {})
    return [s for s in t["actions"]["surface_prod_channels"] if fixed.get(s,1) != 0]


def features(c):
    types = list(c["types"].values())
    actions = [t["actions"] for t in types]
    # Death and division columns refer to enabled actions. Background stochastic events
    # and contact susceptibility are described separately on the task cards.
    targets = {s for t in types for s in t["susceptibility"]["surface"]}
    return [any(a["velocity"] or (t.get("static_actions") or {}).get("random_move_scale",0)
                for t,a in zip(types,actions)),
            any(a["proliferation"]["enabled"] for a in actions),
            any(a["death"]["enabled"] for a in actions), any(a["differentiate"] for a in actions),
            any(targets.intersection(expressed(t)) for t in types),
            any(a["field_endocytosis_channels"] for a in actions),
            *[any(s in a["secreted_release_channels"] for a in actions) for s in SIG]]


def canvas(width,height):
    fig = plt.figure(figsize=(width/72,height/72))
    ax = fig.add_axes([0,0,1,1])
    d.canvas(ax,width,height)
    return fig,ax


def text(ax,x,y,s,**kw):
    return ax.text(x,y,s,ha=kw.pop("ha","left"),va="center",fontsize=kw.pop("size",6),
                   color=kw.pop("color",d.INK),**kw)


def title(ax, panel, heading, lettered):
    left, right = OVERVIEW[panel]
    if lettered:
        text(ax,left+4,8,panel,size=12,weight="bold",color="black")
    text(ax,(left+right)/2,21,heading,ha="center",color="#626363")


def overview(rows,lettered=True,only=None):
    left,right = OVERVIEW[only] if only else (0,WIDTH)
    foot = 66 + 9.1*len(rows) + 8.1     # the note under the table of panel A
    fig,ax=canvas(right-left,max(foot + 10, 214))
    ax.set_xlim(left,right)
    if only != "B":
        title(ax,"A","Cell capabilities and external cues",lettered)
        xs = [111+14*j for j in range(10)]
        for x,label in zip(xs,["Move","Divide","Die","Switch fate","Kill","Uptake","secA","secB","secC","secD"]):
            ax.text(
                x,54,label,fontsize=6,rotation=58,ha="left",va="bottom",rotation_mode="anchor")
        text(ax,257,49,"Surface\nspecies",ha="center")
        text(ax,276,49,"Imposed cue")
        for i,r in enumerate(rows):
            y=66+9.1*i
            ax.plot([5,7],[y,y],lw=3,color=r["family"]["color"])
            text(ax,11,y,r["title"])
            for x,enabled in zip(xs,features(r["cfg"])):
                if enabled: ax.plot(x,y,"o",ms=3,mec="none",color=d.INK)
            text(ax,257,y,str(len({s for t in r["cfg"]["types"].values() for s in expressed(t)})),ha="center")
            text(ax,276,y,r["cue"])
        text(ax,4,foot,"A dot marks an enabled capability in at least one type. secA–D columns mark release.")
    if only != "A":
        x=352
        title(ax,"B","Transport and signal reach",lettered)
        ref=rows[0]["cfg"]["world"]["fields"]
        for xx,head,unit in zip([x,x+49,x+96,x+153],["Signal","Diffusion","Decay","Reach"],
                                ["","distance²/h","1/h","distance"]):
            text(ax,xx,41,head)
            text(ax,xx,48,unit,color=d.MUTED)
        for i,s in enumerate(SIG):
            y=60+16*i
            d.signal(ax,(x+3,y),s,size=3.8)
            text(ax,x+11,y,s)
            diff,dec=ref[s]["diffusion"],ref[s]["decay"]
            for xx,v in zip([x+49,x+96,x+153],[diff,dec,np.sqrt(diff/dec)]):
                text(ax,xx,y,f"{v:.3g}")
        text(ax,x,128,"Reach = √(diffusion / decay)",color=d.MUTED)
        exceptions = [(r,s) for r in rows for s in SIG if any(r["cfg"]["world"]["fields"][s][k]!=ref[s][k] for k in ("diffusion","decay"))]
        assert [(r["id"],s) for r,s in exceptions] == [("109","secA")]
        domains = next(r["cfg"] for r in rows if r["id"] == "020")
        imposed, = domains["exogenous"]["functions"]
        assert (imposed["name"], imposed["output_field"], imposed["params"]["cue_steps"]) == (
            "transient_linear_gradient", "secD", 64)
        tissue, = domains["types"].values()
        assert set(tissue["actions"]["secreted_release_channels"]) == set(SIG[:3])
        assert set(channels(tissue, "field")) == set(SIG)

        r,s=exceptions[0]
        f=r["cfg"]["world"]["fields"][s]
        text(ax,x,152,"Exceptions",color="#626363")
        text(ax,x,166,r["title"])
        d.signal(ax,(x+3,176),s,size=3.8)
        text(ax,x+11,176,s)
        for xx,v in zip([x+49,x+96,x+153],[f["diffusion"],f["decay"],np.sqrt(f["diffusion"]/f["decay"])]):
            text(ax,xx,176,f"{v:.3g}")
        text(ax,x,194,"Positional domains")
        d.signal(ax,(x+3,204),"secD",size=3.8)
        text(ax,x+11,204,"secD")
        text(ax,x+49,204,"Imposed gradient for 64 hours")
    return fig


def names(values):
    return ", ".join(values) or "—"


def channels(t, prefix):
    return sorted({f.split(":")[1] for f in t["observables"]["features"]
                   if f.startswith(prefix + ":")})


def scheduled(t, key):
    schedule = t[key + "_schedule"]
    if not schedule["enabled"]:
        return f"{t[key]:g}"
    if schedule["kind"] != "linear":
        raise ValueError(f"Unsupported {key} schedule: {schedule}")
    return f"{schedule['start']:g} to {schedule['end']:g} ({schedule['steps']:,})"


def training_table(frame, top, training):
    t = training["parameters"]
    def widths(values):
        return " × ".join(map(str, values))

    policy = training["policy"]["params"]
    credit = training["global_credit"]
    input_profiles = {"existing": "Standard critic inputs", "compact_state": "Compact state"}
    per_type = credit["agent_global_critic_hidden_by_type"]
    if (set(per_type) != set(training["trainable_types"])
            or len({tuple(v) for v in per_type.values()}) != 1):
        raise ValueError("The global value head must be reported separately for these cell types")
    if t["algorithm"] != "mappo" or credit["mode"] != "agent_life_gae":
        raise ValueError("Unexpected survey trainer or credit assignment")
    columns = [
        (5, 90, [
            ("Method / optimizer", f"{t['algorithm'].upper()} / {training['optimizer']}"),
            ("Training seed", str(t["seed"])),
            ("Completed updates", f"{training['updates']:,}"),
            ("Parallel environments", f"{t['num_envs']:,}"),
            ("Rollout length", f"{t['horizon']} steps ({t['horizon']} h)"),
            ("PPO epochs per update", str(t["epochs"])),
            ("Configured minibatch", f"{t['minibatch_size']:,}"),
            ("Trainable cell types", ", ".join(training["trainable_types"])),
        ]),
        (166, 252, [
            ("Learning rate", scheduled(t, "learning_rate")),
            ("Entropy coefficient", scheduled(t, "entropy_coef")),
            ("Discount (cell / global)", f"{t['gamma']:g} / {t['global_return_gamma']:g}"),
            ("GAE λ", f"{t['lam']:g}"),
            ("PPO clip (policy / value)", f"{t['clip_eps']:g} / {t['value_clip_eps']:g}"),
            ("Gradient norm limit", f"{t['max_grad_norm']:g}"),
            ("Value loss coefficient", f"{t['value_coef']:g}"),
            ("Value normalization", t["value_norm_algorithm"] if t["use_value_normalization"] else "off"),
        ]),
        (363, 448, [
            ("Actor hidden widths", widths(policy["policy_hidden"])),
            ("Individual critic widths", widths(policy["value_hidden"])),
            ("Cell global critic widths", widths(next(iter(per_type.values())))),
            ("World critic widths", widths(t["global_critic_hidden"])),
            ("Cell global critic inputs", input_profiles[t["agent_global_critic_input_profile"]]),
            ("Global actor weight", scheduled(t, "wG")),
            ("Actor objective", t["actor_advantage_mode"].replace("_", " ")),
            ("Global credit", "GAE over each cell’s life"),
        ]),
    ]
    text(frame, WIDTH / 2, top, "Training configuration", ha="center", size=7)
    for label_x, value_x, rows in columns:
        for i, (label, value) in enumerate(rows):
            y = top + 13 + 10 * i
            text(frame, label_x, y, label)
            text(frame, value_x, y, value)
    text(frame, 5, top + 97, "Scheduled values run linearly from start to target. Parentheses give the schedule length in updates.")


def draw_card(r,letter=None):
    key,c,p = r["id"],r["cfg"],r["panel"]
    channel_bottom = 202 + 11 * len(c["types"])
    training_top = channel_bottom + 16
    height = training_top + 105
    fig,frame = canvas(WIDTH,height)

    def column(x,width,*,pad=0,depth=160):
        ax = fig.add_axes([x/WIDTH,1-(22+depth)/height,(width+2*pad)/WIDTH,depth/height])
        d.canvas(ax,width+2*pad,depth)
        ax.set_xlim(-pad,width+pad)
        return ax

    if letter:
        text(frame,4,8,letter,size=12,weight="bold",color="black")
    text(frame,WIDTH/2,16,r["title"],size=8,ha="center")
    text(frame,WIDTH-6,10,r["family"]["name"],color=r["family"]["color"],ha="right")
    left,middle,right=column(5,152),column(154,165,pad=14,depth=188),column(345,189)
    d.label(left,(76,26),"Intended behavior")
    if key in original.DYNAMIC:
        original.trajectory(left,key)
    else:
        original.spatial(left,key,c,r["start"])
    y=d.content_bounds(left).y1+10
    for i,line in enumerate(original.wrap(left,p.caption,151,6)):
        text(left,76,y+8*i,line,ha="center")
    original.processes(middle,key,c,original.released_field_rates(c),(.2,.2))
    sections = [("Initialization",p.initialization)]
    if p.perturbation:
        sections.append(("Perturbation",p.perturbation))
    sections.append(("Objective",p.objective))
    y=3
    for label,value in sections:
        text(right,0,y,label)
        for line in original.wrap(right,value,131,6):
            text(right,53,y,line)
            y+=7.3
        y+=3
    if p.individual:
        text(right,0,y,"Individual")
        text(right,53,y,"$R_i="+p.individual+"$")
        y+=12
    text(right,0,y,"Global reward")
    text(right,53,y,"$R_g="+p.reward+"$")
    y+=12
    for paragraph in p.definitions.splitlines():
        for line in original.wrap(right,paragraph,188,6):
            text(right,0,y,line,color=d.MUTED)
            y+=7.5
    fig.draw_without_rendering()
    for ax in (left,middle,right):
        d.center_column(ax,top=0,bottom=160)
    d.balance_column_gaps(left,middle,right)
    # Exact per-type channel names supplement the cell glyphs. The positional
    # gradient is imposed on secD itself and also appears among sensed fields.
    cols=[5,44,105,177,253,327,412]
    for x,label in zip(cols,["Cell type","Release","Sense level","Sense gradient","Uptake","Express surface","Sense contact"]):
        text(frame,x,187,label)
    for i,(name,t) in enumerate(c["types"].items()):
        a=t["actions"]
        def compact(ss):
            return names([s[-1] if s in SIG else s for s in ss])
        vals=[name,compact(a["secreted_release_channels"]),compact(channels(t,"field")),
              compact(channels(t,"grad")),compact(a["field_endocytosis_channels"]),
              names(expressed(t)),names([s+"*" if s in channels(t,"contactdir") else s for s in channels(t,"contact")])]
        for x,v in zip(cols,vals):
            text(frame,x,199+11*i,v)
    text(frame,5,channel_bottom,"In the channel table, A–D abbreviate secA–D. * Direction also sensed. A dash indicates an empty interface.")
    training_table(frame, training_top, r["provenance"]["training"])
    from mechanism_grid import check_text
    check_text(fig)
    return fig


def save_page(pdf,fig,stem):
    pdf.savefig(fig,dpi=400)
    plotting.save_figure(fig,stem,formats=("png","svg"),dpi=400,transparent=False)


def main():
    sys.path.insert(0,str(OUT.parent/"survey_mechanisms"))
    d.apply_style()
    PANEL.mkdir(exist_ok=True)
    rows=inputs()
    assert OVERVIEW["A"][0]==0 and OVERVIEW["A"][1]==OVERVIEW["B"][0] and OVERVIEW["B"][1]==WIDTH<=540
    with PdfPages(OUT/(STEM+".pdf")) as pdf:
        save_page(pdf,overview(rows),OUT/STEM)
        for k in OVERVIEW:
            plotting.save_figure(overview(rows,False,k),PANEL/(STEM+"_"+k),formats=("pdf",))
        for letter,r in zip(string.ascii_uppercase[2:2+len(rows)],rows,strict=True):
            path=PANEL/(STEM+"_"+letter)
            plotting.save_figure(draw_card(r),path,formats=("pdf","svg"),transparent=False)
            # Task-card PNGs are lettered as in the compiled PDF.
            fig=draw_card(r,letter)
            pdf.savefig(fig,dpi=400)
            plotting.save_figure(fig,path,formats=("png",),dpi=400,transparent=False)
    (OUT/"inputs.json").write_text(json.dumps([r["provenance"] for r in rows],indent=2)+"\n")


if __name__ == "__main__":
    main()
