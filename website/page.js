// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// What the text of the page adds when scripts run: references beside their citations, the current section, and copying.

const card = document.getElementById('reference'), list = document.getElementById('reference-list');
let cited = null, leaving = 0;

function show(a) {
  clearTimeout(leaving); if (cited === a) return;
  hide(); cited = a;
  card.replaceChildren(...a.dataset.refs.split(' ').map((n) => { const p = document.createElement('p'); p.innerHTML = `${n}. ${document.getElementById(`ref-${n}`).innerHTML}`; return p; }));
  card.hidden = false; card.scrollTop = 0; a.setAttribute('aria-describedby', 'reference');
  const at = a.getBoundingClientRect(), w = card.offsetWidth, h = card.offsetHeight, below = at.bottom + 8 + h < innerHeight || at.top < h + 8;
  card.style.left = `${Math.max(12, Math.min(at.left - 24, document.documentElement.clientWidth - w - 12)) + scrollX}px`;
  card.style.top = `${(below ? at.bottom + 8 : at.top - h - 8) + scrollY}px`;
}
function hide() { clearTimeout(leaving); if (!cited) return; cited.removeAttribute('aria-describedby'); cited = null; card.hidden = true; }
const later = () => { clearTimeout(leaving); leaving = setTimeout(hide, 220); };

for (const a of document.querySelectorAll('.cite a')) {
  let touched = false;
  a.addEventListener('pointerdown', (e) => { touched = e.pointerType !== 'mouse'; });
  a.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') show(a); });
  a.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') later(); });
  a.addEventListener('focus', () => { if (!touched) show(a); });
  a.addEventListener('blur', later);
  a.addEventListener('click', (e) => { if (!touched) { hide(); return; } e.preventDefault(); touched = false; if (cited === a) hide(); else show(a); });
}
card?.addEventListener('pointerenter', () => clearTimeout(leaving));
card?.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') later(); });
addEventListener('keydown', (e) => { if (e.key === 'Escape') hide(); });
document.addEventListener('pointerdown', (e) => { if (cited && !card.contains(e.target) && !e.target.closest?.('.cite a')) hide(); });

function reveal() { // a reference is inside the closed list: open it before going there
  if (list && (/^#ref-\d+$/.test(location.hash) || location.hash === '#references')) { const closed = !list.open; list.open = true; if (closed) document.querySelector(location.hash).scrollIntoView(); }
}
addEventListener('hashchange', reveal); reveal();
let opened = false;
if (list) { addEventListener('beforeprint', () => { opened = list.open; list.open = true; }); addEventListener('afterprint', () => { list.open = opened; }); }

const links = [...document.querySelectorAll('.contents a')], marks = links.map((a) => document.getElementById(a.hash.slice(1)));
let waiting = false, current = null;
function mark() {
  waiting = false; let k = 0;
  marks.forEach((m, i) => { if (m.getBoundingClientRect().top < innerHeight * 0.35) k = i; });
  if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) k = links.length - 1;
  if (links[k] === current) return;
  current?.removeAttribute('aria-current'); current = links[k]; current.setAttribute('aria-current', 'true');
}
addEventListener('scroll', () => { if (!waiting) { waiting = true; requestAnimationFrame(mark); } }, { passive: true }); mark();

const heard = document.createElement('p'); heard.className = 'heard'; heard.setAttribute('role', 'status'); document.body.append(heard); // what a copy button did, for screen readers
const say = (words) => { heard.textContent = ''; setTimeout(() => { heard.textContent = words; }, 50); };

for (const pre of document.querySelectorAll('article pre')) {
  const block = document.createElement('div'), button = document.createElement('button'); block.className = 'block'; button.className = 'copy'; button.type = 'button'; button.textContent = 'Copy';
  button.setAttribute('aria-label', pre.classList.contains('bibtex') ? 'Copy the BibTeX entry' : 'Copy the command');
  pre.replaceWith(block); block.append(pre, button);
  button.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(pre.textContent); button.textContent = 'Copied'; } catch { getSelection().selectAllChildren(pre); button.textContent = 'Selected'; }
    say(button.textContent);
    setTimeout(() => { button.textContent = 'Copy'; }, 1600);
  });
}

const line = document.querySelector('.agent span');
if (line) {
  const button = document.createElement('button'); button.type = 'button'; button.textContent = 'Copy'; button.setAttribute('aria-label', 'Copy the line for a coding agent'); line.parentNode.append(' ', button);
  button.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(line.textContent); button.textContent = 'Copied'; } catch { getSelection().selectAllChildren(line); button.textContent = 'Selected'; }
    say(button.textContent);
    setTimeout(() => { button.textContent = 'Copy'; }, 1600);
  });
}

const link = document.querySelector('.share.link');
link?.addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(link.dataset.link); link.dataset.said = 'Copied'; } catch { link.dataset.said = link.dataset.link; }
  say(link.dataset.said);
  setTimeout(() => { delete link.dataset.said; }, 1600);
});
