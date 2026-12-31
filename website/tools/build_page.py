# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Write the website's page from the text and figures of the manuscript.

    build_page.py             write index.html
    build_page.py --figures   encode the figures again first, after they change
    build_page.py --check     stop with an error if index.html or a figure is out of date
    build_page.py --links     also list the linked files that git does not hold yet

The text comes from paper/submission/text/manuscript.json, the layout from page.html in this folder, and the
addresses from site.json. A phrase that the page relies on and the manuscript no longer contains stops the build.
"""
from __future__ import annotations

from datetime import date
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote_plus

HERE = Path(__file__).resolve().parent
SITE, ROOT = HERE.parent, HERE.parents[1]
SUBMISSION = "paper/submission"
FIGURE = "paper/main_figures/figure{0}/figure{0}.png"
WIDTHS, FALLBACK = (800, 1300, 2000), 1600
SURVEY_CROP = (0, 0.022, 1, 0.483)                    # Figure 4A as a share of Figure 4: left, top, right, bottom

# Where each figure goes: after the paragraph that starts with these words.
FIGURES = {1: "An ideal computational circuit design system", 2: "To see whether Teloscope could similarly learn",
           3: "We selected one of these task variants", 4: "To what extent can Teloscope address", 5: "Multicellular circuit design space is vast and largely unexplored. Strikingly"}
ALT = {
    1: "Diagram and plots in 15 panels. Cellular capabilities are composed into multicellular circuit designs that perform collective functions. The Teloscope framework specifies a goal and environment, specifies cellular capabilities, learns policies by multi-agent reinforcement, and explains the learned circuit. The lower panels show population size control: the task, training, trained behavior, response functions, and the symbolic circuit.",
    2: "Diagrams and plots in 13 panels. Loss-of-sensing mutants cause runaway growth in the naive size control circuit but not in the mutant-trained circuit, which has a biphasic proliferation response. The same comparison is shown for a circuit that holds two cell types at an equal ratio.",
    3: "Diagrams, simulation snapshots and plots in 9 panels. A flat sheet of cells grows into a tall, narrow protuberance. Short-range attraction and long-range repulsion set cell movement, and the level and gradient of secA separate linking cells, which die less often, from edge cells.",
    4: "Panel A shows early and late simulation snapshots of the 18 survey tasks in six families. Panels B to D are schematics of the mechanisms for noisy migration, spot spacing and immune surveillance, each beside the same system without one key step.",
    5: "Two linked cycles. Teloscope turns task specifications into designs for synthetic systems, on the left, and natural systems, on the right. Experiments on both adjust the task specifications.",
}
# Live pictures beside the text: before the paragraph that starts with these words. The words are those of Figures 3 and 4.
LIVE = {
    "How does protuberance formation work in this task?": [
        ("protuberance_formation", "Protuberance formation", "Trained cells break symmetry and extend a protuberance from a flat sheet. Shading colors indicate concentrations of secA (gold) and secD (purple).")],
    "Despite being trained from randomly initialized neural networks": [
        ("noisy_migration", "Noisy migration", "Cells secrete a guidance signal and take it back up where the cue is low. The signal peaks on the target side, and cells migrate up its gradient."),
        ("spot_spacing", "Spot spacing", "Spots inhibit their neighbors and drive de-differentiation of newer neighbor spots. Undifferentiated cells support the differentiated state of neighboring spots.")],
    "While the above tasks specified what the cell collective should do": [
        ("immune_surveillance", "Immune surveillance", "Contact with healthy cells keeps the cell-killing ligand level low. Contact with pathogens outweighs inhibition and raises the ligand level.")],
}
# Names in the text that open a task, by the start of the paragraph.
SURVEY_NAMES = {"cued aggregation": "cued_aggregation", "group sizing": "group_sizing", "partner sorting": "partner_sorting", "core-shell assembly": "core_shell_assembly",
                "noisy migration": "noisy_migration", "axis selection": "axis_selection", "organizer election": "organizer_election", "spot spacing": "spot_spacing",
                "positional domains": "positional_domains", "scale-invariant morphogen": "scale_invariant_morphogen", "scale-dependent gradient": "scale_dependent_gradient",
                "stem proportioning": "stem_proportioning", "population control": "population_control", "developmental zonation": "developmental_zonation",
                "synchronized oscillation": "synchronized_oscillation", "traveling waves": "traveling_waves", "signal relay": "signal_relay", "immune surveillance": "immune_surveillance"}
NAMED = {"To what extent can Teloscope address": {f"({k})": v for k, v in SURVEY_NAMES.items()},
         "Despite being trained from randomly initialized neural networks": {"noisy migration": "noisy_migration", "spot spacing": "spot_spacing"},
         "While the above tasks specified": {"immune surveillance": "immune_surveillance"},
         "We first focused spatial Teloscope on a classic task": {"protuberance": "protuberance_formation"}}
CONTENTS = {"Results": None, "Teloscope generates interpretable multicellular designs": "Interpretable designs", "Teloscope elucidates a design principle for mutant suppression": "Mutant suppression",
            "Extending Teloscope to spatial multicellularity": "Spatial multicellularity", "Teloscope reveals principles of protuberance formation": "Protuberance formation",
            "Teloscope enables systematic exploration of the multicellular design landscape": "The design landscape", "Discussion": None}
MAIN = ("Results", "Discussion")
BACK = ("Acknowledgements", "Author contributions", "Funding", "Competing interests", "Data and code availability", "AI use declaration", "Supplementary information")
COMMANDS = ("uv sync --locked", "uv run --locked biomarl-example watch population_size", "uv run --locked biomarl-example train population_size --updates 128",
            "uv run --locked biomarl-animate tasks/cued_aggregation/runs/seed2 --output cued_aggregation.mp4")

site = json.loads((SITE / "site.json").read_text())
linked = {}                                       # repository path -> the page links to it


def need(condition, message):
    if not condition:
        raise SystemExit(f"build_page.py: {message}")


def github(path, view="blob"):
    need((ROOT / path).exists(), f"{path} is linked but does not exist")
    linked[path] = True
    branch = site["website_branch"] if path.split("/")[0] == "website" else site["branch"]
    return f"{site['repository']}/{view}/{branch}/{path}"


def plain(text):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", text))).strip()


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", plain(text).lower()).strip("-")


def link(href, text, attributes=""):
    return f'<a href="{html.escape(href)}"{attributes}>{text}</a>'


# Inline markup of the manuscript ---------------------------------------------------------------------

LETTERS = r"(?:[A-Z](?![a-z])(?:[–,] ?(?=[A-Z](?![a-z])))?)*"
MENTION = re.compile(rf"Extended Data Figs?\. [\d–]+{LETTERS}|Supplementary Note [\d.]*\d|Supplementary Video \d|Fig\. \d{LETTERS}|Methods")


def mention(match):
    text = re.sub(r"(Figs?\.|Note|Video) (?=\d)", "\\1\u00a0", match.group(0))       # a number stays on the line of its figure
    if text.startswith("Fig.\u00a0"):
        return link(f"#figure-{text[5]}", text)
    if text.startswith("Supplementary Video"):
        return link(github(f"{SUBMISSION}/supplementary_video_{text[-1]}.mp4"), text)
    name = "extended_data" if text.startswith("Extended") else "supplementary_information" if text.startswith("Supplementary") else "manuscript"
    return link(github(f"{SUBMISSION}/{name}.pdf"), text)


def citation(match):
    if not re.fullmatch(r"[\d,–]+", match.group(1)):
        return match.group(0)
    out = []
    for part in match.group(1).split(","):
        ends = [int(v) for v in part.split("–")]
        numbers = range(ends[0], ends[-1] + 1)
        out.append(link(f"#ref-{ends[0]}", part, f' data-refs="{" ".join(map(str, numbers))}"'))
    return f'<sup class="cite">{",".join(out)}</sup>'


def inline(text):
    text = re.sub(r"<b>(.*?)</b>", lambda m: f"<b>{MENTION.sub(mention, m.group(1))}</b>", text)
    text = re.sub(r"<sup>(.*?)</sup>", citation, text)
    return re.sub(r'(?<!["\w])https://github\.com/erichamc/teloscope', lambda m: link(m.group(0), "github.com/erichamc/teloscope"), text)


# Parts of the page -----------------------------------------------------------------------------------

def widths(full):
    return sorted({min(w, full) for w in WIDTHS})


def figure(n, legend):
    title = re.match(rf"<b>Figure {n}\. (.*?\.)(?: A)?</b>(.*)$", legend, re.S)
    need(title, f"the legend of Figure {n} does not start as expected")
    body = ("<b>A</b>" if legend[:title.end(1) + 6].rstrip().endswith("A</b>") else "") + title.group(2).lstrip()
    from PIL import Image
    w, h = Image.open(ROOT / FIGURE.format(n)).size
    sources = ", ".join(f"figures/figure{n}-{v}.avif {v}w" for v in widths(w))
    return f"""<figure class="plate" id="figure-{n}">
<a class="zoom" href="{github(FIGURE.format(n), 'raw')}" target="_blank" rel="noopener" aria-label="Figure {n}, full size"><picture><source type="image/avif" srcset="{sources}" sizes="(min-width: 1180px) 960px, (min-width: 700px) calc(100vw - 80px), calc(100vw - 32px)"><img src="figures/figure{n}.webp" width="{w}" height="{h}" loading="lazy" decoding="async" alt="{html.escape(ALT[n])}"></picture></a>
<figcaption><p class="legend-title"><span>Figure {n}.</span> {title.group(1)} <a class="full" href="{github(FIGURE.format(n), 'raw')}" target="_blank" rel="noopener">Full size</a></p>
<p class="legend">{inline(body)}</p></figcaption>
</figure>"""


def aspect(task):
    """Width over height of a live picture."""
    survey = json.loads((SITE / "survey.json").read_text())
    region = next(look for look in survey["tasks"] + survey["others"] if look["task"] == task).get("region")
    return round((region[3] - region[1]) / (region[2] - region[0]), 4) if region else 1


def live(entries, legends):
    out = []
    for task, label, words in entries:
        out.append(f'<figure class="live" data-task="{task}"><a class="picture" href="#{task}" data-task="{task}" aria-label="{label}: open the larger view" style="--aspect: {aspect(task)}"></a><p class="live-under"></p><figcaption><b>{label}.</b> {words}</figcaption></figure>')
    return f'<div class="beside{" pair" if len(out) > 1 else ""}">' + "\n".join(out) + "</div>"


def body(main, legends):
    """The introduction, Results and Discussion."""
    start = next(i for i, p in enumerate(main) if plain(p) == "Main text:") + 1
    stop = next(i for i, p in enumerate(main) if plain(p) == BACK[0])
    figures, pictures, names, headings, out, contents = dict(FIGURES), dict(LIVE), dict(NAMED), dict(CONTENTS), ['<section aria-label="Introduction">'], []
    for text in main[start:stop]:
        words = plain(text)
        if text == f"<b>{text[3:-4]}</b>":
            need(words in headings, f"the heading “{words}” is new: give it a place in CONTENTS")
            short, top = headings.pop(words), words in MAIN
            if top:
                out.append(f'</section>\n<section aria-labelledby="{slug(words)}">')
            out.append(f'<h{2 if top else 3} id="{slug(words)}">{words}</h{2 if top else 3}>')
            contents.append((slug(words), short or words, top))
            continue
        for key in [k for k in names if words.startswith(k)]:
            for name, task in names.pop(key).items():
                inside = name.strip("()")
                need(name in text, f"“{name}” is missing from the paragraph “{key}…”")
                text = text.replace(name, name.replace(inside, link(f"#{task}", inside, f' data-task="{task}"')), 1)
        for key in [k for k in pictures if words.startswith(k)]:
            out.append(live(pictures.pop(key), legends))
        out.append(f"<p>{inline(text)}</p>")
        for n in [n for n, key in figures.items() if words.startswith(key)]:
            out.append(figure(n, legends[n - 1])); figures.pop(n)
    for left in (figures, pictures, names, headings):
        need(not left, f"no paragraph or heading of the manuscript starts with: {list(left.values() if left is figures else left)}")
    return "\n".join(out + ["</section>"]), contents


def back(main):
    out = []
    for i, name in enumerate(BACK):
        at = next((k for k, p in enumerate(main) if plain(p) == name), None)
        need(at, f"the section “{name}” is missing")
        end = next(k for k in range(at + 1, len(main)) if plain(main[k]) in BACK + ("References",))
        if name == "Supplementary information":
            need("a single PDF" in main[at + 1], "the statement on supplementary information has changed")
            main = main[:at + 1] + [main[at + 1].replace("a single PDF", "a " + link(github(f"{SUBMISSION}/preprint.pdf"), "single PDF"))] + main[at + 2:]
        out.append(f'<h3 id="{slug(name)}">{name}</h3>\n' + "\n".join(f"<p>{inline(p)}</p>" for p in main[at + 1:end]))
    return "\n".join(out)


def references(main):
    at = next(i for i, p in enumerate(main) if plain(p) == "References")
    out = []
    for n, text in enumerate(main[at + 1:], 1):
        number = re.match(r"(\d+)\.\s+", text)
        need(number and int(number.group(1)) == n, f"reference {n} is out of order: {text[:60]}")
        out.append(f'<li id="ref-{n}">{text[number.end():]}</li>')
    return "\n".join(out), len(out)


def head(main):
    title, authors, *rest = main[:6]
    names = re.sub(r"<sup>(.*?)</sup>", lambda m: f'<sup>{m.group(1).replace(",*", "")}</sup>', authors)
    need(plain(title) == manuscript["title"] and "Ethan Richman" in authors and rest[2].startswith("* Correspondence: "), "the title page has changed")
    return plain(title), names, [re.sub(r"(<sup>[^<]*?)\s*</sup>\s*", r"\1</sup>", p) for p in (rest[0], rest[1], rest[3])], plain(rest[2]).removeprefix("* Correspondence: ")


def cite(title):
    p, year = site["preprint"], site["preprint"]["date"][:4]
    bib = " and ".join(f"{a['family']}, {a['given']}" for a in site["authors"])
    short = " &amp; ".join(f"{a['family']}, {' '.join(w[0] + '.' for w in a['given'].split())}" for a in site["authors"])
    doi = f"https://doi.org/{p['doi']}"
    return {"doi": doi, "reading": f"{short} {title}. <i>{p['server']}</i> {link(doi, doi)} ({year}).",
            "bibtex": f"@article{{richman{year}denovo,\n  author  = {{{bib}}},\n  title   = {{{{De novo}} discovery of multicellular circuits}},\n  journal = {{{p['server']}}},\n  year    = {{{year}}},\n  doi     = {{{p['doi']}}},\n  url     = {{{doi}}},\n  note    = {{Preprint}}\n}}"}


ICONS = {                                         # drawn in a square of 24 units
    "X": '<path d="M18.9 1.15h3.68l-8.04 9.19L24 22.85h-7.41l-5.8-7.59-6.63 7.59H.47l8.6-9.83L0 1.15h7.59l5.24 6.94ZM17.61 20.64h2.04L6.49 3.24H4.3Z"/>',
    "Bluesky": '<path d="M12 10.8C10.91 8.69 7.95 4.75 5.2 2.8 2.57.94 1.56 1.27.9 1.57.14 1.91 0 3.08 0 3.77c0 .69.38 5.65.62 6.48.82 2.73 3.72 3.66 6.39 3.36-3.91.58-7.39 2-2.83 7.08 5.01 5.19 6.87-1.11 7.82-4.31.95 3.2 2.05 9.27 7.73 4.31 4.27-4.31 1.17-6.5-2.74-7.08 2.67.3 5.57-.63 6.39-3.36.24-.83.62-5.79.62-6.48 0-.69-.14-1.86-.9-2.2-.66-.3-1.67-.62-4.3 1.24C16.05 4.75 13.09 8.69 12 10.8Z"/>',
    "LinkedIn": '<path d="M5.6 8.6H1.7V22h3.9ZM3.65 2a2.3 2.3 0 1 0 0 4.6 2.3 2.3 0 0 0 0-4.6ZM22.3 14.3c0-3.8-2-6-5.2-6-1.9 0-3.1 1-3.7 2V8.6H9.6V22h3.9v-7c0-1.8.9-2.9 2.4-2.9s2.5 1 2.5 2.9v7h3.9Z"/>',
    "link": '<path d="M10 14a4.6 4.6 0 0 0 6.5 0l4-4A4.6 4.6 0 0 0 14 3.5l-1.6 1.6M14 10a4.6 4.6 0 0 0-6.5 0l-4 4A4.6 4.6 0 0 0 10 20.5l1.6-1.6"/>',
}


def share(title, url):
    """Plain links that open a post for the reader to edit. Nothing is loaded from these services."""
    both, words, at = quote_plus(f"{title} {url}"), quote_plus(title), quote_plus(url)
    links = {"X": f"https://x.com/intent/post?text={words}&url={at}", "Bluesky": f"https://bsky.app/intent/compose?text={both}", "LinkedIn": f"https://www.linkedin.com/sharing/share-offsite/?url={at}"}
    icon = lambda name: f'<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">{ICONS[name]}</svg>'
    return "\n".join([*(f'<a class="share" href="{html.escape(link)}" target="_blank" rel="noopener" aria-label="Share on {name}" title="Share on {name}">{icon(name)}</a>' for name, link in links.items()),
                      f'<button class="share link" type="button" data-link="{url}" aria-label="Copy the link to this page" title="Copy link">{icon("link")}</button>'])


def card(title, summary, url):
    """What search engines and shared links show."""
    tag = lambda key, name, value: f'<meta {key}="{name}" content="{html.escape(value)}">'
    return [tag("name", "description", summary), f'<link rel="canonical" href="{url}">',
            tag("property", "og:type", "article"), tag("property", "og:title", title), tag("property", "og:description", summary), tag("property", "og:url", url),
            tag("property", "og:image", f"{site['address']}/card.jpg"), tag("property", "og:image:width", "1200"), tag("property", "og:image:height", "630"),
            tag("property", "og:image:alt", "Cells of twelve survey tasks, each performing its task under trained policies"), tag("name", "twitter:card", "summary_large_image")]


def meta(title, summary, doi):
    p, address = site["preprint"], site["address"]
    names = [f"{a['given']} {a['family']}" for a in site["authors"]]
    tag = lambda key, name, value: f'<meta {key}="{name}" content="{html.escape(value)}">'
    tags = [*card(title, summary, f"{address}/"),
            tag("name", "citation_title", title), *(tag("name", "citation_author", f"{a['family']}, {a['given']}") for a in site["authors"]),
            tag("name", "citation_publication_date", p["date"].replace("-", "/")), tag("name", "citation_journal_title", p["server"]), tag("name", "citation_doi", p["doi"]), tag("name", "citation_abstract_html_url", doi)]
    data = {"@context": "https://schema.org", "@type": "ScholarlyArticle", "headline": title, "name": title, "description": summary, "datePublished": p["date"], "url": f"{address}/", "sameAs": doi,
            "identifier": {"@type": "PropertyValue", "propertyID": "DOI", "value": p["doi"]}, "author": [{"@type": "Person", "name": n, "affiliation": "California Institute of Technology"} for n in names],
            "isAccessibleForFree": True, "license": "https://creativecommons.org/licenses/by/4.0/", "creativeWorkStatus": "Preprint", "image": f"{address}/card.jpg"}
    return "\n".join(tags + [f'<script type="application/ld+json">{json.dumps(data, ensure_ascii=False)}</script>'])


def page():
    main, legends = [t for *_, t in manuscript["Main text"]], [t for *_, t in manuscript["Figure legends"]]
    title, authors, affiliations, correspondence = head(main)
    abstract = main[6]
    need(abstract.startswith("Tissue homeostasis, development, and immunity"), "the abstract is not where it was")
    summary = re.search(r"Here (we introduce Teloscope, .*?natural principles\.)", abstract)
    need(summary, "the abstract no longer introduces Teloscope in the words of the page description")
    readme = (ROOT / "README.md").read_text()
    for command in COMMANDS:
        need(command in readme, f"the README no longer gives the command: {command}")
    text, contents = body(main, legends)
    entries = [("survey", "Survey of tasks", True), ("abstract", "Abstract", True), *contents, ("using-teloscope", "Using Teloscope", True), ("cite", "Citation and files", True), ("references", "References", True)]
    reference_list, count = references(main)
    quote, posted = cite(title), date.fromisoformat(site["preprint"]["date"])
    slots = {
        "title": title, "authors": authors, "affiliations": "".join(f"<span>{a}</span> " for a in affiliations), "correspondence": correspondence, "abstract": abstract, "body": text, "back": back(main),
        "references": reference_list, "count": str(count), "meta": meta(title, summary.group(1)[0].upper() + summary.group(1)[1:], quote["doi"]),
        "contents": "\n".join(f'<li{"" if top else " class=\"sub\""}><a href="#{i}">{name}</a></li>' for i, name, top in entries),
        "reading": quote["reading"], "bibtex": html.escape(quote["bibtex"]), "doi": quote["doi"], "server": site["preprint"]["server"], "repository": site["repository"], "data": site["data"],
        "share": share(title, f"{site['address']}/"), "date": f"{posted:%B} {posted.day}, {posted.year}",
    }
    template = (HERE / "page.html").read_text()
    template = re.sub(r"\{\{(blob|raw|tree):(.*?)\}\}", lambda m: github(m.group(2), m.group(1)), template)
    template = re.sub(r"\{\{command:(\d)\}\}", lambda m: COMMANDS[int(m.group(1))], template)
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: slots[m.group(1)], template)
    return out, main, legends


# Checks ----------------------------------------------------------------------------------------------

def verify(out, main, legends):
    ids = re.findall(r'\bid="([^"]+)"', out)
    need(len(ids) == len(set(ids)), f"repeated ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    survey = json.loads((SITE / "survey.json").read_text())
    tasks = {t["task"] for t in survey["tasks"] + survey.get("others", [])}
    lost = {h for h in re.findall(r'href="#([^"]+)"', out) if h not in ids and h not in tasks} | {t for t in re.findall(r'data-task="([^"]+)"', out) if t not in tasks}
    need(not lost, f"links without a target: {sorted(lost)}")
    shown = re.sub(r"\s+", "", plain(re.sub(r'<a class="full".*?</a>', "", out)))
    skip = ("Main text:", "<b>References")
    for text in main[6:] + legends:
        words = re.sub(r"^\d+\. ", "", plain(text))
        if text.startswith("<b>Figure "):
            words = re.sub(r"^Figure \d\. ", "", words)
        words = words.replace("https://github.com", "github.com")
        need(re.sub(r"\s+", "", words) in shown or plain(text) in skip, f"not on the page: {words[:90]}")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode():
    from concurrent.futures import ProcessPoolExecutor
    (SITE / "figures").mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(encode_one, range(1, 6)))
    (HERE / "figures.json").write_text(json.dumps({FIGURE.format(n): digest(ROOT / FIGURE.format(n)) for n in range(1, 6)}, indent=2) + "\n")


def encode_one(n):
    from PIL import Image
    image, out = Image.open(ROOT / FIGURE.format(n)).convert("RGB"), SITE / "figures"
    resized = lambda im, w: im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    for w in widths(image.width):
        resized(image, w).save(out / f"figure{n}-{w}.avif", quality=52 if n == 4 else 60, speed=2)
    resized(image, FALLBACK).save(out / f"figure{n}.webp", quality=76, method=6)
    if n == 4:
        l, t, r, b = SURVEY_CROP
        resized(image.crop((int(l * image.width), int(t * image.height), int(r * image.width), int(b * image.height))), 1600).save(out / "survey.webp", quality=74, method=6)


if __name__ == "__main__":
    manuscript = json.loads((ROOT / SUBMISSION / "text/manuscript.json").read_text())
    if "--figures" in sys.argv:
        encode()
    need((HERE / "figures.json").exists(), "encode the figures first, with --figures")
    old = [p for p, d in json.loads((HERE / "figures.json").read_text()).items() if digest(ROOT / p) != d]
    need(not old, f"changed since they were encoded: {old}. Run with --figures")
    out, main, legends = page()
    verify(out, main, legends)
    if "--check" in sys.argv:
        need((SITE / "index.html").exists() and (SITE / "index.html").read_text() == out, "index.html is out of date. Run build_page.py")
        print("index.html and the figures are up to date")
    else:
        (SITE / "index.html").write_text(out)
        print(f"index.html: {len(out.encode()) / 1024:.0f} KB")
    if "--links" in sys.argv:
        held = set(subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n"))
        for path in sorted(linked):
            if path not in held and not any(h.startswith(path + "/") for h in held):
                print(f"not in git yet: {path}")
