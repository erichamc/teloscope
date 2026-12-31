// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// Below the larger view of a survey task: how its cells work, from Supplementary Note 3 (written by tools/build_mechanisms.py).
// It is loaded once the reader comes to it.

const here = (path) => new URL(path, import.meta.url);
let style; // of the equations

export class Mechanism {
  constructor(dialog, body) {
    this.dialog = dialog; this.section = document.createElement('section'); this.section.className = 'mechanism'; this.section.setAttribute('aria-label', 'Mechanism of the trained policy'); body.append(this.section);
    this.card = document.createElement('div'); this.card.className = 'panel-card'; this.card.hidden = true; this.card.setAttribute('role', 'group'); dialog.append(this.card);
    new IntersectionObserver((seen) => { this.near = seen.at(-1).isIntersecting; if (this.near) this.load(); }, { root: null, rootMargin: '0px 0px 80px' }).observe(this.section);
    this.listen();
  }
  set(task) { // the task to show, or null for none
    this.hide(); this.task = task; this.loading = null; this.section.hidden = !task; this.section.replaceChildren(...(task ? [this.line('Loading…')] : []));
    if (task && this.near) this.load();
  }
  line(text) { const p = document.createElement('p'); p.className = 'from'; p.textContent = text; return p; }
  load() { return (this.loading ??= this.task ? this.read() : null); }
  async reach(behavior) { const { task } = this; await this.load(); if (this.task === task) this.section.scrollIntoView({ behavior }); } // its place is known once it has its content
  async read() {
    const { task, section } = this;
    style ??= new Promise((ok) => { const l = document.createElement('link'); l.rel = 'stylesheet'; l.onload = l.onerror = ok; l.href = here('./katex/katex.min.css'); document.head.append(l); });
    try {
      const [answer] = await Promise.all([fetch(here(`./mechanisms/${task}.html`)), style]); if (!answer.ok) throw new Error(answer.status);
      const text = await answer.text(); if (this.task === task) section.innerHTML = text;
    } catch {
      if (this.task !== task) return;
      const again = document.createElement('button'); again.type = 'button'; again.textContent = 'Try again'; again.onclick = () => { this.loading = null; section.replaceChildren(this.line('Loading…')); this.load(); };
      section.replaceChildren(this.line('This section could not be loaded.'), again);
    }
  }

  // A panel named in the text appears beside its mention: while the pointer is over it, or until dismissed after a click.
  listen() {
    const { section, card, dialog } = this, mention = (e) => e.target.closest?.('button.panel');
    let leaving = 0; const later = () => { clearTimeout(leaving); if (!this.pinned) leaving = setTimeout(() => this.hide(), 220); };
    section.addEventListener('pointerover', (e) => { const b = mention(e); if (!b || e.pointerType !== 'mouse' || this.pinned) return; clearTimeout(leaving); leaving = setTimeout(() => this.show(b), this.from ? 0 : 120); });
    section.addEventListener('pointerout', (e) => { if (mention(e) && e.pointerType === 'mouse') later(); });
    card.addEventListener('pointerenter', () => clearTimeout(leaving)); card.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') later(); });
    section.addEventListener('click', (e) => { const b = mention(e); if (!b) return; clearTimeout(leaving); if (this.pinned && this.from === b) this.hide(); else { this.show(b); this.pinned = true; } });
    dialog.addEventListener('pointerdown', (e) => { if (this.from && !card.contains(e.target) && !mention(e)) this.hide(); });
    dialog.addEventListener('keydown', (e) => { if (e.key === 'Escape' && this.from) { e.preventDefault(); this.hide(); } });
    dialog.addEventListener('scroll', () => { if (this.from) this.hide(); }, { capture: true, passive: true });
    addEventListener('resize', () => this.hide());
    section.addEventListener('focusout', (e) => { if (mention(e) && this.from) this.hide(); });
  }
  show(mention) {
    if (this.from === mention) return;
    this.hide(); this.from = mention; mention.setAttribute('aria-expanded', 'true');
    const { card, section } = this;
    card.replaceChildren(...[...mention.dataset.panels].map((letter) => { const image = section.querySelector(`img[data-panel="${letter}"]`).cloneNode(); image.loading = 'eager'; return image; }));
    card.setAttribute('aria-label', mention.textContent); card.hidden = false; card.scrollTop = 0;
    const at = mention.getBoundingClientRect(), w = card.offsetWidth, h = card.offsetHeight, above = at.top - 8 - h, below = at.bottom + 8;
    card.style.left = `${Math.max(8, Math.min(at.left - 24, innerWidth - w - 8))}px`;
    card.style.top = `${above >= 8 || at.top > innerHeight - at.bottom ? Math.max(above, 8) : Math.min(below, innerHeight - h - 8)}px`;
  }
  hide() { this.pinned = false; if (!this.from) return; this.from.setAttribute('aria-expanded', 'false'); this.from = null; this.card.hidden = true; }
}
