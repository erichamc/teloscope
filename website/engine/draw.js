// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// Draw views with WebGL 2, following the shader of framework/biomarl/viz/renderer.py: a dark ground, the glow of
// each ligand, then cells as discs. All views share one canvas, and each has its own rectangle in it.

const FIELD_VS = `#version 300 es
in vec2 q; out vec2 uv; void main() { uv = vec2(q.x, 1. - q.y); gl_Position = vec4(q * 2. - 1., 0., 1.); }`;
const FIELD_FS = `#version 300 es
precision highp float; precision highp sampler2DArray;
uniform sampler2DArray F; uniform int n; uniform vec3 color[6]; uniform vec2 range[6]; uniform vec2 dim, shift, corner, span; uniform float alpha, gamma, smoothing; uniform bool wrap, flip;
in vec2 uv; out vec4 o;
float at(ivec2 p, int f) { ivec2 d = ivec2(dim); p = wrap ? ((p % d) + d) % d : clamp(p, ivec2(0), d - 1);
  return texelFetch(F, ivec3(p, f), 0).r; }
float level(vec2 p, int f) { vec2 b = floor(p), t = p - b; ivec2 i = ivec2(b);
  float v = mix(mix(at(i, f), at(i + ivec2(1, 0), f), t.x), mix(at(i + ivec2(0, 1), f), at(i + ivec2(1, 1), f), t.x), t.y);
  return pow(clamp((v - range[f].x) / (range[f].y - range[f].x), 0., 1.), gamma); }
void main() {
  vec2 w = corner + (flip ? vec2(uv.x, 1. - uv.y) : uv) * span, p = (w + shift) * dim - .5; vec3 glow = vec3(0.); float cover = 0.;
  for (int f = 0; f < n; f++) {
    float v = level(p, f);
    v = mix(v, (v + level(p + vec2(1, 0), f) + level(p - vec2(1, 0), f) + level(p + vec2(0, 1), f) + level(p - vec2(0, 1), f)) * .2, smoothing);
    float a = clamp(v * alpha, 0., 1.); glow += color[f] * a; cover = max(cover, a);
  }
  o = vec4(mix(vec3(14., 18., 28.), vec3(6., 8., 14.), w.y) / 255. * (1. - cover) + glow, 1.);
}`;
const DISC_VS = `#version 300 es
in vec2 q, at; in float r, a; in vec3 rgb; uniform vec2 corner, size; uniform float height; uniform bool flip; out vec2 d; out vec4 c; out float soft;
void main() { float px = r / size.x * height; soft = .5 / px; d = (q * 2. - 1.) * (1. + 2. * soft); c = vec4(rgb, a);
  vec2 w = (at + d.yx * r - corner) / size; if (flip) w.x = 1. - w.x; gl_Position = vec4(w.y * 2. - 1., 1. - w.x * 2., 0., 1.); }`;
const DISC_FS = `#version 300 es
precision highp float; in vec2 d; in vec4 c; in float soft; out vec4 o;
void main() { float a = c.a * (1. - smoothstep(1. - soft, 1. + soft, length(d))); o = vec4(c.rgb * a, a); }`;

const COPY_FS = `#version 300 es
precision highp float; uniform sampler2D T; uniform vec2 corner; out vec4 o; void main() { o = vec4(texelFetch(T, ivec2(gl_FragCoord.xy - corner), 0).rgb, 1.); }`;

export class Painter {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext('webgl2', { antialias: false, alpha: true, preserveDrawingBuffer: true });
    if (!gl) throw new Error('This browser does not provide WebGL 2.');
    const program = (...sources) => {
      const p = gl.createProgram();
      sources.forEach((source, k) => {
        const s = gl.createShader(k ? gl.FRAGMENT_SHADER : gl.VERTEX_SHADER); gl.shaderSource(s, source); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        gl.attachShader(p, s);
      });
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const { name } = gl.getActiveUniform(p, i); u[name.replace('[0]', '')] = gl.getUniformLocation(p, name); }
      return { p, u, vao: gl.createVertexArray() };
    };
    this.field = program(FIELD_VS, FIELD_FS); this.disc = program(DISC_VS, DISC_FS); this.copy = program(FIELD_VS, COPY_FS);
    // Overlapping glows can exceed white. They are kept above white until the cells are drawn over them, which needs a
    // buffer of half floats; a browser without one draws straight to the canvas, slightly darker there.
    this.bright = gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float') ? { buffer: gl.createFramebuffer(), texture: gl.createTexture(), w: 0, h: 0 } : null;
    const quad = gl.createBuffer(); this.instances = gl.createBuffer(); this.levels = gl.createTexture();
    const attribute = ({ p }, name, size, stride = 0, at = 0) => { const l = gl.getAttribLocation(p, name); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, gl.FLOAT, false, stride, at); gl.vertexAttribDivisor(l, stride ? 1 : 0); };
    gl.bindBuffer(gl.ARRAY_BUFFER, quad); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    for (const s of [this.field, this.copy, this.disc]) { gl.bindVertexArray(s.vao); attribute(s, 'q', 2); }
    gl.bindVertexArray(this.disc.vao); gl.bindBuffer(gl.ARRAY_BUFFER, this.instances);
    attribute(this.disc, 'at', 2, 28, 0); attribute(this.disc, 'r', 1, 28, 8); attribute(this.disc, 'a', 1, 28, 12); attribute(this.disc, 'rgb', 3, 28, 16);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.levels);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, k, gl.NEAREST);
    gl.enable(gl.SCISSOR_TEST); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }
  start(box) { // where the next view is drawn
    const { gl, bright } = this, [, , w, h] = box;
    if (!bright) { gl.viewport(...box); gl.scissor(...box); return; }
    gl.bindFramebuffer(gl.FRAMEBUFFER, bright.buffer);
    if (w > bright.w || h > bright.h) {
      bright.w = Math.max(w, bright.w); bright.h = Math.max(h, bright.h);
      gl.bindTexture(gl.TEXTURE_2D, bright.texture); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, bright.w, bright.h, 0, gl.RGBA, gl.HALF_FLOAT, null);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, bright.texture, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); this.bright = null; this.start(box); return; }
    }
    gl.viewport(0, 0, w, h); gl.scissor(0, 0, w, h);
  }
  finish(box) {
    const { gl, bright, copy } = this;
    if (!bright) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(...box); gl.scissor(...box); gl.disable(gl.BLEND);
    gl.useProgram(copy.p); gl.bindVertexArray(copy.vao); gl.bindTexture(gl.TEXTURE_2D, bright.texture); gl.uniform2f(copy.u.corner, box[0], box[1]);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
  // view: { sim: { H, W, size, wrap }, look, levels, discs, center }; box: left, bottom, width and height in device pixels.
  // look.region (y0, x0, y1, x1) shows part of the world, measured after it is centered.
  draw({ sim: { H, W, size, wrap }, look, levels, discs, center }, box) {
    const [y0, x0, y1, x1] = look.region ?? [0, 0, ...size];
    const { gl, field, disc } = this, n = look.fields.length, shift = size.map((v, d) => center[d] - v / 2);
    this.start(box); gl.disable(gl.BLEND);
    gl.useProgram(field.p); gl.bindVertexArray(field.vao); gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.levels);
    gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R32F, W, H, n, 0, gl.RED, gl.FLOAT, levels);
    gl.uniform1i(field.u.n, n); gl.uniform2f(field.u.dim, W, H); gl.uniform2f(field.u.shift, shift[1] / size[1], shift[0] / size[0]);
    gl.uniform2f(field.u.corner, x0 / size[1], y0 / size[0]); gl.uniform2f(field.u.span, (x1 - x0) / size[1], (y1 - y0) / size[0]);
    gl.uniform3fv(field.u.color, look.fields.flatMap((f) => f.color.map((c) => c / 255))); gl.uniform2fv(field.u.range, look.fields.flatMap((f) => f.range));
    gl.uniform1f(field.u.alpha, look.alpha); gl.uniform1f(field.u.gamma, look.gamma); gl.uniform1f(field.u.smoothing, look.smooth);
    gl.uniform1i(field.u.wrap, +wrap); gl.uniform1i(field.u.flip, +look.flip);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    const rows = [], copies = (v, L, r) => { // a cell across a periodic edge shows on both sides
      if (!wrap) return [v];
      const w = ((v % L) + L) % L; return w < r ? [w, w + L] : w > L - r ? [w, w - L] : [w];
    };
    for (const [y, x, r, a, R, G, B] of discs) for (const v of copies(y - shift[0], size[0], r)) for (const w of copies(x - shift[1], size[1], r)) rows.push(v, w, r, a, R / 255, G / 255, B / 255);
    gl.enable(gl.BLEND); gl.useProgram(disc.p); gl.bindVertexArray(disc.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instances); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(rows), gl.STREAM_DRAW);
    gl.uniform2f(disc.u.corner, y0, x0); gl.uniform2f(disc.u.size, y1 - y0, x1 - x0); gl.uniform1f(disc.u.height, box[3]); gl.uniform1i(disc.u.flip, +look.flip);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, rows.length / 7);
    this.finish(box);
  }
}
