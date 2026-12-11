"""GPU backend of the shaded renderer: OpenGL 3.3 through a headless EGL context (moderngl).

Same scene, camera model, lighting model (`shading.PlantLights`: lamp grid, bounced light,
baked and per-frame overhead occlusion) and camera response (bloom, blur, tone curve,
vignette, noise) as the CPU renderer of `shading.py` (smooth normals on rounded parts
included), plus what only pays off on a GPU:

* 4x MSAA and mipmapped, anisotropically filtered floor and roof textures,
* screen-space ambient occlusion (corners, under shelves, between boxes),
* a polished floor that mirrors the whole scene, not only the roof.

The image is not bit-exact with the CPU path (GPU floating point, different filtering).
The ground truth still comes from the CPU raster, which shares geometry and camera model.

`available()` decides whether this backend is used (`OPENFLEET_RENDER=auto|gpu|cpu`):
in `auto` it needs a hardware OpenGL driver; software rasterisers fall back to the CPU.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
from collections import OrderedDict

import numpy as np

from openfleet.vision import shading

SAMPLES = 4  # MSAA samples of the main pass
FAR = 150.0
FLOOR_MARGIN = 40.0  # m of floor drawn around the plant
REFL_SIGMA = 1.0 / 26.0  # vertical smear of floor reflections, fraction of the image height
REFL_SHARP = 1.0 / 90.0  # the same on a smooth (coated) floor
SSAO_RADIUS = 0.35  # m
SSAO_STRENGTH = 0.9

_lock = threading.RLock()
_state: dict = {"pid": None, "ctx": None, "plants": OrderedDict(), "frames": {}, "progs": {}}

# ---------------------------------------------------------------------- availability
_PROBE = (
    "import moderngl; c = moderngl.create_standalone_context(backend='egl', require=330); "
    "print(c.info['GL_RENDERER'])"
)


def _probe() -> str | None:
    """Renderer name of a test context created in a child process (a broken driver can
    crash the process), or None. Cached in the environment for child processes."""
    cached = os.environ.get("OPENFLEET_GPU_RENDERER")
    if cached is not None:
        return cached or None
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=60)
        name = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        name = ""
    os.environ["OPENFLEET_GPU_RENDERER"] = name
    return name or None


def available() -> bool:
    """True if shaded frames are rendered on the GPU (see the module docstring)."""
    mode = os.environ.get("OPENFLEET_RENDER", "auto").lower()
    if mode == "cpu":
        return False
    try:
        import moderngl  # noqa: F401
    except ImportError:
        if mode == "gpu":
            raise
        return False
    name = _probe()
    if name is None:
        if mode == "gpu":
            raise RuntimeError("OPENFLEET_RENDER=gpu but no OpenGL 3.3 context could be created")
        return False
    software = any(s in name.lower() for s in ("llvmpipe", "softpipe", "swrast"))
    return mode == "gpu" or not software


def _ctx():
    import moderngl

    if _state["pid"] != os.getpid():  # first use, or a forked child: contexts do not survive fork
        _state.update(
            pid=os.getpid(), ctx=None, plants=OrderedDict(), frames={}, progs={}, empty={}, dynocc=None
        )
    if _state["ctx"] is None:
        _state["ctx"] = moderngl.create_standalone_context(backend="egl", require=330)
    return _state["ctx"]


# ---------------------------------------------------------------------- shaders
_COMMON = """
uniform float P[18];
uniform vec2 mat_spec[18];
uniform float layer_z[12];
uniform sampler2DArray occ_tex; uniform vec3 occ_geo; uniform int occ_n;
uniform sampler2DArray wide_tex; uniform vec3 wide_geo;
uniform sampler2D dyn0; uniform sampler2D dyn1; uniform vec3 dyn_geo;
uniform sampler3D grid_a; uniform sampler3D grid_b;
uniform vec3 eye;
uniform sampler2D ssao_tex; uniform int use_ssao; uniform vec2 frame_size;

uint uhash(int ix, int iy, int seed) {
    uint h = uint(ix) * 374761393u + uint(iy) * 668265263u + uint(seed) * 1274126177u;
    h = (h ^ (h >> 13u)) * 1103515245u;
    return h ^ (h >> 16u);
}
float hashf(int ix, int iy, int seed) { return float(uhash(ix, iy, seed)) / 4294967296.0; }

float vnoise(float x, float y, int seed) {
    float fx0 = floor(x), fy0 = floor(y);
    int ix = int(fx0), iy = int(fy0);
    float fx = x - fx0, fy = y - fy0;
    float sx = fx * fx * (3.0 - 2.0 * fx), sy = fy * fy * (3.0 - 2.0 * fy);
    float a = hashf(ix, iy, seed), b = hashf(ix + 1, iy, seed);
    float c = hashf(ix, iy + 1, seed), d = hashf(ix + 1, iy + 1, seed);
    return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
}
float tri(float x) { float f = x - floor(x); return f < 0.5 ? 2.0 * f : 2.0 - 2.0 * f; }

void cell(float x, float size, float nominal, out int i, out float off, out float w) {
    int n = max(int(floor(size / nominal + 0.5)), 1);
    w = size / float(n);
    i = clamp(int(floor(x / w)), 0, n - 1);
    off = x - float(i) * w;
}

float carton(float lh, float wh, float lv, float wv, bool top, int seed) {
    int ih, iv; float oh, ch, ov, cv;
    cell(lh, wh, 0.42, ih, oh, ch);
    cell(lv, wv, top ? 0.32 : 0.3, iv, ov, cv);
    float tone = 0.86 + 0.2 * hashf(ih, iv, seed);
    float t = tone * (0.93 + 0.07 * vnoise(lh * 30.0, lv * 30.0, seed));
    float seam = min(min(oh, ch - oh), min(ov, cv - ov));
    if (seam < 0.006) return t * 0.55;
    if (seam < 0.02) t *= 0.84 + 0.16 * (seam - 0.006) / 0.014;
    bool tape = abs(oh - 0.5 * ch) < 0.025;
    if (top) { if (tape) return 1.08 + 0.06 * hashf(ih, iv, seed + 5); }
    else if (tape && (ov < 0.065 || cv - ov < 0.065)) return 1.05;
    return t;
}

float crate(float lh, float wh, float lv, float wv, bool top, int seed) {
    int ih, iv; float oh, ch, ov, cv;
    cell(lh, wh, 0.6, ih, oh, ch);
    cell(lv, wv, 0.32, iv, ov, cv);
    if (top) { float rim = min(min(oh, ch - oh), min(lv, wv - lv)); return rim > 0.04 ? 0.6 : 1.0; }
    if (min(ov, cv - ov) < 0.008 || min(oh, ch - oh) < 0.006) return 0.5;
    float t = 0.97 + 0.05 * hashf(ih, iv, seed);
    if (cv - ov < 0.035) return t * 1.04;
    if (cv - ov < 0.085 && abs(oh - 0.5 * ch) < 0.06) return 0.25;
    return t * (0.9 + 0.1 * tri(ov / 0.04));
}

float block(float lh, float lv, int seed) {
    int row = int(floor(lv / 0.2));
    float ov = lv - float(row) * 0.2;
    float x = lh + ((row & 1) != 0 ? 0.2 : 0.0);
    int col = int(floor(x / 0.4));
    float oh = x - float(col) * 0.4;
    float pores = 0.95 + 0.07 * vnoise(lh * 35.0, lv * 35.0, seed + 1);
    if (ov < 0.012 || oh < 0.01) return (ov > 0.006 ? 0.74 : 0.82) * pores;
    return (0.95 + 0.07 * hashf(col, row, seed)) * pores;
}

float wear(int mat, float hh, float z, int seed) {
    if (mat == 4 || mat == 5 || mat == 16 || mat == 17) {
        float f = 1.0 - z / 0.7;
        if (f > 0.0) return 1.0 - (0.08 + 0.22 * vnoise(hh * 1.7, z * 2.5, seed + 5)) * f * f;
        return 1.0;
    }
    if (mat == 3 && z < 0.5) {
        float s = vnoise(hh * 1.8, z * 30.0, seed + 6);
        if (s > 0.84) return 0.5 + 2.5 * (1.0 - s);
    }
    return 1.0;
}

float texture_m(int mat, float a, float b, float h, float vv, int seed) {
    if (mat == 1) {
        float tone = 0.86 + 0.28 * hashf(seed, 7, 3);
        float knot = vnoise(a * 4.0, b * 4.0, seed + 2);
        float across = b + 0.035 * knot * knot;
        float grain = vnoise(a * 1.3, across * 45.0, seed), fine = vnoise(a * 9.0, across * 140.0, seed + 1);
        float k = 1.0 - 1.4 * max(0.0, knot - 0.78);
        return tone * (0.74 + 0.32 * grain + 0.10 * fine) * k;
    }
    if (mat == 2) return 0.9 + 0.08 * vnoise(a * 3.0, b * 3.0, seed) + 0.05 * vnoise(a * 40.0, b * 40.0, seed + 1);
    if (mat == 3) {
        float s = vnoise(a * 25.0, b * 6.0, seed);
        return (0.97 + 0.04 * vnoise(a * 4.0, b * 4.0, seed + 1)) * (s > 0.95 ? 0.78 : 1.0);
    }
    if (mat == 4) {
        float n = 0.6 * vnoise(h * 0.8, vv * 0.8, seed) + 0.4 * vnoise(h * 6.0, vv * 6.0, seed + 1);
        float stain = vnoise(h * 2.5, vv * 0.25, seed + 2);
        float grime = max(0.0, 1.0 - abs(vv) * 1.6) * (0.30 - 0.22 * stain);
        return (0.84 + 0.24 * n) * (0.9 + 0.1 * stain - grime);
    }
    if (mat == 5) return (0.8 + 0.22 * tri(h * 5.0)) * (0.95 + 0.06 * vnoise(h * 0.5, vv * 0.5, seed));
    if (mat == 17) { float r = tri(vv * 10.0); return (0.93 + 0.08 * r * r) * (0.95 + 0.06 * vnoise(h * 0.4, vv * 1.5, seed)); }
    if (mat == 6) return 0.88 + 0.14 * vnoise(a * 55.0, b * 55.0, seed) + 0.05 * vnoise(a * 4.0, b * 4.0, seed + 1);
    if (mat == 9) return 0.85 + 0.2 * vnoise(a * 30.0, b * 30.0, seed);
    if (mat == 10) return 0.88 + 0.2 * vnoise(a * 1.5, vv * 18.0, seed);
    if (mat == 11) return 1.3;
    if (mat == 13) return 0.88 + 0.14 * vnoise(a * 2.0, b * 90.0, seed);
    if (mat == 14) return (tri(vv * 12.5) > 0.72 ? 0.5 : 1.0) * (0.97 + 0.05 * vnoise(a * 4.0, b * 4.0, seed));
    if (mat == 8) return 0.97 + 0.04 * vnoise(a * 6.0, b * 6.0, seed);
    return 1.0;
}

float occl(sampler2DArray tex, vec3 geo, int nl, vec3 q) {
    int k; float t;
    if (q.z <= layer_z[0]) { k = 0; t = 0.0; }
    else if (q.z >= layer_z[nl - 1]) { k = nl - 2; t = 1.0; }
    else { k = 0; while (layer_z[k + 1] < q.z) k++; t = (q.z - layer_z[k]) / (layer_z[k + 1] - layer_z[k]); }
    vec2 size = vec2(textureSize(tex, 0).xy);
    vec2 g = clamp((q.xy - geo.xy) / geo.z, vec2(0.0), size - 1.001);
    vec2 uv = (g + 0.5) / size;
    return mix(texture(tex, vec3(uv, float(k))).r, texture(tex, vec3(uv, float(k + 1))).r, t);
}

// moving actors: 8 soft layers packed in two RGBA textures
float dyn_layer(vec2 uv, int k) { return k < 4 ? texture(dyn0, uv)[k] : texture(dyn1, uv)[k - 4]; }
float occl_dyn(vec3 q) {
    int k; float t;
    if (q.z <= layer_z[0]) { k = 0; t = 0.0; }
    else if (q.z >= layer_z[7]) { k = 6; t = 1.0; }
    else { k = 0; while (layer_z[k + 1] < q.z) k++; t = (q.z - layer_z[k]) / (layer_z[k + 1] - layer_z[k]); }
    vec2 size = vec2(textureSize(dyn0, 0));
    vec2 uv = (clamp((q.xy - dyn_geo.xy) / dyn_geo.z, vec2(0.0), size - 1.001) + 0.5) / size;
    return mix(dyn_layer(uv, k), dyn_layer(uv, k + 1), t);
}

// lamp irradiance on normal n at p; light direction; bounced light
float lamp(vec3 p, vec3 n, out vec3 ldir, out float bounce) {
    vec3 size = vec3(textureSize(grid_a, 0));
    vec3 g = clamp(vec3(p.x / 0.25, p.y / 0.25, p.z / 1.25), vec3(0.0), size - 1.001);
    vec3 uvw = (g + 0.5) / size;
    vec3 A = texture(grid_a, uvw).rgb;  // up, +x, -x
    vec3 B = texture(grid_b, uvw).rgb;  // +y, -y, bounce
    bounce = texture(grid_b, vec3(uvw.xy, 0.5 / size.z)).b;
    ldir = vec3(A.y - A.z, B.x - B.y, A.x);
    return A.x * max(n.z, 0.0) + A.y * max(n.x, 0.0) + A.z * max(-n.x, 0.0) + B.x * max(n.y, 0.0) + B.y * max(-n.y, 0.0);
}

vec3 haze(vec3 c, float dist) {
    float f = dist / (dist + P[4]);
    return c * (1.0 - f) + vec3(P[11], P[12], P[13]) * f;
}
vec3 tint() { return vec3(P[8], P[9], P[10]); }
float ssao_at() {
    if (use_ssao == 0) return 1.0;
    return texture(ssao_tex, gl_FragCoord.xy / frame_size).r;
}
"""

_GEOM_VS = """
#version 330
uniform mat4 mvp; uniform int mirror;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_fn; in vec3 in_col; in vec2 in_ab; in vec4 in_ext;
in vec3 in_flag; in ivec2 in_ms;
out vec3 v_pos; out vec3 v_vpos; out vec3 v_nrm; out vec2 v_ab;
flat out vec3 v_fn; flat out vec3 v_col; flat out vec4 v_ext; flat out vec3 v_flag; flat out ivec2 v_ms;
void main() {
    vec3 vp = in_pos;
    if (mirror == 1) vp.z = -vp.z;
    gl_Position = mvp * vec4(vp, 1.0);
    v_pos = in_pos; v_vpos = vp; v_nrm = in_nrm; v_ab = in_ab;
    v_fn = in_fn; v_col = in_col; v_ext = in_ext; v_flag = in_flag; v_ms = in_ms;
}
"""

_GEOM_FS = (
    """
#version 330
in vec3 v_pos; in vec3 v_vpos; in vec3 v_nrm; in vec2 v_ab;
flat in vec3 v_fn; flat in vec3 v_col; flat in vec4 v_ext; flat in vec3 v_flag; flat in ivec2 v_ms;
out vec4 o;
"""
    + _COMMON
    + """
void main() {
    int mat = v_ms.x, seed = v_ms.y;
    float dist = length(v_vpos - eye);
    if (mat == 12) { o = vec4(haze(v_col * 1.8, dist), 1.0); return; }
    vec3 fn = v_fn;
    vec3 n = normalize(v_nrm);
    float a = v_ab.x, b = v_ab.y;
    vec4 e = v_ext;
    bool av = v_flag.x > 0.5;
    float hh = av ? a : b, vv = av ? b : a;
    float tex;
    if (mat == 2 || mat == 15 || mat == 16) {
        float lh, wh, lv, wv;
        if (av) { lh = a - e.x; wh = e.y - e.x; lv = b - e.z; wv = e.w - e.z; }
        else { lh = b - e.z; wh = e.w - e.z; lv = a - e.x; wv = e.y - e.x; }
        if (v_flag.y < 0.0) lv = wv - lv;
        bool top = abs(fn.z) > 0.7;
        tex = mat == 2 ? carton(lh, wh, lv, wv, top, seed) : mat == 16 ? block(lh, lv, seed) : crate(lh, wh, lv, wv, top, seed);
    } else {
        tex = texture_m(mat, a, b, hh, vv, seed);
    }
    tex *= wear(mat, hh, v_pos.z, seed);
    float ea = min(a - e.x, e.y - a), eb = min(b - e.z, e.w - b);
    float ew = min(0.02, 0.18 * min(e.y - e.x, e.w - e.z) + 1e-6);
    float em = max(min(ea, eb) / ew, 0.0);
    if (em < 1.0 && mat != 6 && mat != 7 && v_flag.z < 0.5) tex *= 1.0 - P[6] * (1.0 - em) * (1.0 - em);
    vec3 p = v_pos;
    float reach = 0.06 + 0.24 * (1.0 - abs(fn.z));
    vec3 q = vec3(p.xy + reach * fn.xy, p.z + 0.06 * fn.z);
    float oc = max(occl(occ_tex, occ_geo, occ_n, q), occl_dyn(q));
    float ow = P[17] * occl(wide_tex, wide_geo, occ_n, q);
    vec3 l; float bounce;
    float el = lamp(p, n, l, bounce);
    float hemi = (0.75 - 0.25 * n.z) * bounce / (1.0 + p.z / BOUNCE_HEIGHT);
    float near = min(1.0 - p.z / 0.35, 1.0);  // never past full strength below the floor
    float ao = near > 0.0 ? 1.0 - P[7] * near * near : 1.0;
    oc = max(oc, 0.7 * ow);
    float ss = ssao_at();
    float light = (P[0] * hemi * (1.0 - ow) * (1.0 - 0.6 * P[2] * oc) * ss + P[1] * el * (1.0 - P[2] * oc) * mix(1.0, ss, 0.35)) * ao;
    float spec = 0.0;
    float ks = mat_spec[mat].x;
    if (ks > 0.0) {
        float ll = length(l) + 1e-9;
        vec3 view = normalize(p - eye);
        vec3 hv = l / ll - view;
        float hl = length(hv) + 1e-9;
        float nh = dot(n, hv) / hl, nl = dot(n, l) / ll;
        if (nh > 0.0 && nl > 0.0) {
            float s = pow(nh, exp2(mat_spec[mat].y));
            spec = P[5] * ks * ll * P[1] * s * nl * 3.0 * (1.0 - P[2] * oc);
        }
    }
    o = vec4(haze((v_col * tex * light + spec) * tint(), dist), 1.0);
}
"""
)

_PLANE_VS = """
#version 330
uniform mat4 mvp; uniform int mirror; uniform float plane_z; uniform vec4 rect;
out vec3 v_pos; out vec3 v_vpos;
void main() {
    vec2 c = vec2(gl_VertexID == 1 || gl_VertexID == 2 ? rect.z : rect.x, gl_VertexID >= 2 ? rect.w : rect.y);
    v_pos = vec3(c, plane_z);
    v_vpos = vec3(c, mirror == 1 ? -plane_z : plane_z);
    gl_Position = mvp * vec4(v_vpos, 1.0);
}
"""

_ROOF_FS = (
    """
#version 330
in vec3 v_pos; in vec3 v_vpos; out vec4 o;
uniform sampler2D roof_tex; uniform float ceil_res;
"""
    + _COMMON
    + """
void main() {
    vec2 size = vec2(textureSize(roof_tex, 0));
    vec3 sky = texture(roof_tex, (v_pos.xy / ceil_res + 0.5) / size).rgb;
    o = vec4(haze(sky * tint(), length(v_vpos - eye)), 1.0);
}
"""
)

_FLOOR_FS = (
    """
#version 330
in vec3 v_pos; in vec3 v_vpos; out vec4 o;
uniform sampler2D floor_tex; uniform float floor_res; uniform sampler2D finish_tex;
uniform sampler2D refl_tex; uniform sampler2D refl_sharp;
"""
    + _COMMON
    + """
void main() {
    vec3 p = vec3(v_pos.xy, 0.0);
    vec3 q = vec3(p.xy, 0.05);
    float oc = max(occl(occ_tex, occ_geo, occ_n, q), occl_dyn(q));
    float ow = P[17] * occl(wide_tex, wide_geo, occ_n, q);
    vec3 l; float bounce;
    float el = lamp(p, vec3(0.0, 0.0, 1.0), l, bounce);
    float ss = ssao_at();
    float light = 0.6 * P[0] * bounce * (1.0 - ow) * (1.0 - 0.6 * P[2] * oc) * ss
                + P[1] * el * (1.0 - P[2] * max(oc, 0.7 * ow)) * mix(1.0, ss, 0.35);
    float dist = length(p - eye);
    vec2 size = vec2(textureSize(floor_tex, 0));
    vec2 fuv = (p.xy / floor_res + 0.5) / size;
    vec3 alb = texture(floor_tex, fuv).rgb;
    vec3 fin = texture(finish_tex, fuv).rgb;  // gloss / 2, roughness, grain / 2
    float g = 1.0 - eye.z / dist;
    float k = min(P[3] * 2.0 * fin.r * (0.004 + 0.996 * g * g * g * g * g) * (1.0 - 0.7 * oc), 0.9);
    float fade = max(1.0 - dist / 3.0, 0.0);
    light *= 1.0 + 2.0 * fin.b * (0.03 * (vnoise(p.x * 1.7, p.y * 1.7, 12) - 0.5)
                                  + 0.08 * fade * (vnoise(p.x * 320.0, p.y * 320.0, 13) - 0.5));
    // the mirrored scene, smeared along the view direction (vertical in the image): a little
    // on a smooth floor, a lot on a rough one
    vec2 ruv = gl_FragCoord.xy / frame_size;
    vec3 refl = mix(texture(refl_sharp, ruv).rgb, texture(refl_tex, ruv).rgb, fin.g);
    // the mirrored scene already carries tint and haze over its whole light path
    o = vec4(haze(alb * light * (1.0 - k) * tint(), dist) + refl * k, 1.0);
}
"""
)

_FULL_VS = """
#version 330
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

# view-space depth and normal of every pixel (no MSAA): input of the SSAO pass
_DEPTH_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos; in vec3 in_nrm;
out vec3 v_pos; out vec3 v_nrm;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); v_pos = in_pos; v_nrm = in_nrm; }
"""
_DEPTH_FS = """
#version 330
in vec3 v_pos; in vec3 v_nrm; out vec4 o;
void main() { o = vec4(normalize(v_nrm), 1.0); }
"""
_DEPTH_PLANE_VS = """
#version 330
uniform mat4 mvp; uniform vec4 rect;
out vec3 v_pos; out vec3 v_nrm;
void main() {
    vec2 c = vec2(gl_VertexID == 1 || gl_VertexID == 2 ? rect.z : rect.x, gl_VertexID >= 2 ? rect.w : rect.y);
    v_pos = vec3(c, 0.0); v_nrm = vec3(0.0, 0.0, 1.0);
    gl_Position = mvp * vec4(v_pos, 1.0);
}
"""

_SSAO_FS = """
#version 330
uniform sampler2D depth_tex; uniform sampler2D nrm_tex;
uniform mat4 view;  // world -> camera (OpenCV axes)
uniform vec4 intr;  // fx, fy, cx, cy of the full frame
uniform vec2 full; uniform vec2 target; uniform float near; uniform float far; uniform float radius; uniform float strength;
out vec4 o;
float lin(float d) { float z = d * 2.0 - 1.0; return 2.0 * near * far / (far + near - z * (far - near)); }
vec3 cam_pos(vec2 px, float z) { return vec3((px.x - intr.z) / intr.x * z, (px.y - intr.w) / intr.y * z, z); }
uint uh(uint x) { x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; return x ^ (x >> 16u); }
void main() {
    vec2 uv = gl_FragCoord.xy / target;
    float d = texture(depth_tex, uv).r;
    if (d >= 1.0) { o = vec4(1.0); return; }
    vec2 px = uv * full - 0.5;
    float z = lin(d);
    vec3 P0 = cam_pos(px, z);
    vec3 N = normalize(mat3(view) * texture(nrm_tex, uv).xyz);
    uint s = uh(uint(gl_FragCoord.x) * 1973u + uint(gl_FragCoord.y) * 9277u);
    float occ = 0.0;
    const int K = 12;
    for (int i = 0; i < K; i++) {
        s = uh(s + uint(i));
        float r1 = float(s & 1023u) / 1023.0, r2 = float((s >> 10) & 1023u) / 1023.0, r3 = float((s >> 20) & 1023u) / 1023.0;
        vec3 dir = normalize(vec3(r1 * 2.0 - 1.0, r2 * 2.0 - 1.0, r3 * 2.0 - 1.0) + N * 1.05);
        float len = radius * mix(0.15, 1.0, float(i + 1) / float(K));
        vec3 S = P0 + dir * len;
        if (S.z < near) continue;
        vec2 sp = vec2(intr.x * S.x / S.z + intr.z, intr.y * S.y / S.z + intr.w);
        vec2 suv = (sp + 0.5) / full;
        if (suv.x < 0.0 || suv.y < 0.0 || suv.x > 1.0 || suv.y > 1.0) continue;
        float sz = lin(texture(depth_tex, suv).r);
        float range = smoothstep(0.0, 1.0, radius / abs(z - sz));
        occ += (sz < S.z - 0.02 ? 1.0 : 0.0) * range;
    }
    o = vec4(clamp(1.0 - strength * occ / float(K), 0.0, 1.0));
}
"""

# moving actors seen from above: highest geometry per cell (MAX blending)
_HEIGHT_VS = """
#version 330
uniform vec3 win;  // origin x, origin y, size (m)
in vec3 in_pos; out float v_z;
void main() { gl_Position = vec4((in_pos.xy - win.xy) / win.z * 2.0 - 1.0, 0.0, 1.0); v_z = in_pos.z; }
"""
_HEIGHT_FS = """
#version 330
in float v_z; out vec4 o;
void main() { o = vec4(v_z); }
"""
# soft layers "geometry above layer_z[k]": separable Gaussian of the 8 masks, two RGBA targets
_DYN_H_FS = """
#version 330
uniform sampler2D height; uniform float layer_z[8]; uniform float sigma; uniform int radius;
layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1;
void main() {
    ivec2 size = textureSize(height, 0), p = ivec2(gl_FragCoord.xy);
    vec4 a = vec4(0.0), b = vec4(0.0); float wsum = 0.0;
    for (int i = -radius; i <= radius; i++) {
        float w = exp(-0.5 * float(i * i) / (sigma * sigma));
        int x = p.x + i;
        float h = (x < 0 || x >= size.x) ? 0.0 : texelFetch(height, ivec2(x, p.y), 0).r;
        a += w * vec4(greaterThan(vec4(h), vec4(layer_z[0], layer_z[1], layer_z[2], layer_z[3]) + 0.02));
        b += w * vec4(greaterThan(vec4(h), vec4(layer_z[4], layer_z[5], layer_z[6], layer_z[7]) + 0.02));
        wsum += w;
    }
    o0 = a / wsum; o1 = b / wsum;
}
"""
_DYN_V_FS = """
#version 330
uniform sampler2D src0; uniform sampler2D src1; uniform float sigma; uniform int radius; uniform float spread;
layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1;
void main() {
    ivec2 size = textureSize(src0, 0), p = ivec2(gl_FragCoord.xy);
    vec4 a = vec4(0.0), b = vec4(0.0); float wsum = 0.0;
    for (int i = -radius; i <= radius; i++) {
        float w = exp(-0.5 * float(i * i) / (sigma * sigma));
        int y = p.y + i;
        if (y >= 0 && y < size.y) { a += w * texelFetch(src0, ivec2(p.x, y), 0); b += w * texelFetch(src1, ivec2(p.x, y), 0); }
        wsum += w;
    }
    o0 = min(a / wsum * spread, 1.0); o1 = min(b / wsum * spread, 1.0);
}
"""

_BLUR4_FS = """
#version 330
uniform sampler2D src; out vec4 o;
void main() {
    vec2 size = vec2(textureSize(src, 0));
    vec4 acc = vec4(0.0);
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++)
        acc += texture(src, (gl_FragCoord.xy + vec2(i, j) * 1.5) / vec2(textureSize(src, 0)));
    o = acc / 9.0;
}
"""

_BRIGHT_FS = """
#version 330
uniform sampler2D src; uniform int factor; out vec4 o;
// above-threshold light (bloom, glare) and, in alpha, the mean log luminance (auto exposure)
void main() {
    ivec2 base = ivec2(gl_FragCoord.xy) * factor;
    vec3 acc = vec3(0.0); float lg = 0.0;
    for (int j = 0; j < factor; j++) for (int i = 0; i < factor; i++) {
        vec3 c = texelFetch(src, base + ivec2(i, j), 0).rgb;
        acc += max(c - 1.2, 0.0);
        lg += log(dot(c, vec3(0.0722, 0.7152, 0.2126)) + 1e-3);
    }
    float n = float(factor * factor);
    o = vec4(acc / n, lg / n);
}
"""

_MEAN_FS = """
#version 330
uniform sampler2D src; out vec4 o;
// one fragment: the mean of the whole (quarter-resolution) source
void main() {
    ivec2 size = textureSize(src, 0);
    vec4 acc = vec4(0.0);
    for (int y = 0; y < size.y; y++) {
        vec4 row = vec4(0.0);
        for (int x = 0; x < size.x; x++) row += texelFetch(src, ivec2(x, y), 0);
        acc += row / float(size.x);
    }
    o = acc / float(size.y);
}
"""

_GAUSS_FS = """
#version 330
uniform sampler2D src; uniform vec2 dir; uniform float sigma; uniform int radius; out vec4 o;
void main() {
    ivec2 size = textureSize(src, 0);
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 acc = vec3(0.0); float wsum = 0.0;
    for (int i = -radius; i <= radius; i++) {
        float w = exp(-0.5 * float(i * i) / (sigma * sigma));
        ivec2 q = clamp(p + ivec2(dir) * i, ivec2(0), size - 1);
        acc += w * texelFetch(src, q, 0).rgb; wsum += w;
    }
    o = vec4(acc / wsum, 1.0);
}
"""

_BOX_FS = """
#version 330
uniform sampler2D src; uniform int width; out vec4 o;
void main() {
    ivec2 size = textureSize(src, 0);
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 acc = vec3(0.0);
    int lo = -(width / 2);
    for (int i = 0; i < width; i++) acc += texelFetch(src, clamp(p + ivec2(lo + i, 0), ivec2(0), size - 1), 0).rgb;
    o = vec4(acc / float(width), 1.0);
}
"""

_LENS_FS = """
#version 330
uniform sampler2D src; uniform sampler2D glow1; uniform sampler2D glow2; uniform sampler2D stats;
uniform float bloom; uniform float glare; uniform float aberration;
out vec4 o;
void main() {
    vec2 size = vec2(textureSize(src, 0));
    vec2 uv = gl_FragCoord.xy / size;
    vec3 c = texelFetch(src, ivec2(gl_FragCoord.xy), 0).rgb;
    if (aberration != 0.0) {  // lateral chromatic aberration, as shading.lateral_aberration
        c.r = texture(src, 0.5 + (uv - 0.5) * (1.0 - aberration)).r;
        c.b = texture(src, 0.5 + (uv - 0.5) * (1.0 + aberration)).b;
    }
    if (bloom > 0.0) c += (texture(glow1, uv).rgb + texture(glow2, uv).rgb) * bloom;
    if (glare > 0.0) c += texelFetch(stats, ivec2(0), 0).rgb * glare;
    o = vec4(c, 1.0);
}
"""

_TONE_FS = """
#version 330
uniform sampler2D src; uniform sampler2D curve; uniform sampler2D stats;
uniform float exposure; uniform float auto_exposure; uniform float vignette; uniform float noise;
uniform float saturation; uniform int seed;
out vec4 o;
uint uhash(int ix, int iy, int sd) {
    uint h = uint(ix) * 374761393u + uint(iy) * 668265263u + uint(sd) * 1274126177u;
    h = (h ^ (h >> 13u)) * 1103515245u;
    return h ^ (h >> 16u);
}
float hashf(int ix, int iy, int sd) { return float(uhash(ix, iy, sd)) / 4294967296.0; }
float gauss(int ix, int iy, int sd) {
    float u = hashf(ix, iy, sd) + hashf(ix, iy, sd + 1) + hashf(ix, iy, sd + 2) + hashf(ix, iy, sd + 3);
    return (u - 2.0) * 1.7320508075688772;
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec2 size = vec2(textureSize(src, 0));
    vec3 c = texelFetch(src, p, 0).rgb;
    float gain = 1.0;
    if (auto_exposure > 0.0) {
        float lg = texelFetch(stats, ivec2(0), 0).a;
        gain = clamp(pow(AE_KEY / exp(lg), auto_exposure), AE_MIN, AE_MAX);
    }
    float dx = (float(p.x) - size.x / 2.0) / (size.x / 2.0), dy = (float(p.y) - size.y / 2.0) / (size.y / 2.0);
    float vg = 1.0 - vignette * (dx * dx + dy * dy) / 2.0;
    float shared_n = noise > 0.0 ? gauss(p.x, p.y, seed) : 0.0;
    float k = noise / NOISE_REF;
    vec3 a;
    for (int ch = 0; ch < 3; ch++) {
        float v = max(c[ch] * exposure * gain * vg, 0.0);
        float x = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
        if (noise > 0.0) {  // shot + read noise, before the sRGB curve
            float s = k * sqrt((x * gain + READ_NOISE * gain * gain) / (0.18 + READ_NOISE));
            x += s * (shared_n + 0.4 * gauss(3 * p.x + ch, p.y, seed + 17));
        }
        a[ch] = x;
    }
    float lum = dot(a, vec3(0.0722, 0.7152, 0.2126));
    a = lum + saturation * (a - lum);
    int steps = textureSize(curve, 0).x - 1;
    vec3 outc;
    for (int ch = 0; ch < 3; ch++) {
        int i = clamp(int(a[ch] * float(steps) + 0.5), 0, steps);
        outc[ch] = floor(texelFetch(curve, ivec2(i, 0), 0).r) / 255.0;
    }
    o = vec4(outc, 1.0);
}
"""


def _program(name: str, vs: str, fs: str):
    progs = _state["progs"]
    if name not in progs:
        for const in ("BOUNCE_HEIGHT", "AE_KEY", "READ_NOISE", "NOISE_REF"):
            fs = fs.replace(const, repr(float(getattr(shading, const))))
        fs = fs.replace("AE_MIN", repr(float(shading.AE_RANGE[0]))).replace(
            "AE_MAX", repr(float(shading.AE_RANGE[1]))
        )
        progs[name] = _ctx().program(vertex_shader=vs, fragment_shader=fs)
    return progs[name]


# ---------------------------------------------------------------------- geometry
VERTEX = np.dtype(
    [
        ("pos", "f4", 3),
        ("nrm", "f4", 3),
        ("fn", "f4", 3),
        ("col", "f4", 3),
        ("ab", "f4", 2),
        ("ext", "f4", 4),
        ("flag", "f4", 3),
        ("ms", "i4", 2),
    ]
)
_FORMAT = "3f 3f 3f 3f 2f 4f 3f 2i"
_ATTRS = ("in_pos", "in_nrm", "in_fn", "in_col", "in_ab", "in_ext", "in_flag", "in_ms")


def face_normals(verts: np.ndarray) -> np.ndarray:
    n = np.cross(verts[:, 2] - verts[:, 0], verts[:, 3] - verts[:, 1])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def vertex_normals(verts: np.ndarray, fn: np.ndarray, smooth: np.ndarray | None) -> np.ndarray:
    """(N,4,3) normals: averaged over the corners rounded parts share, else the face normal."""
    vn = np.repeat(fn[:, None, :], 4, axis=1)
    idx = np.flatnonzero(smooth) if smooth is not None else np.zeros(0, np.int64)
    if idx.size:
        corners = verts[idx].reshape(-1, 3)
        key = np.round(corners * 2e3).astype(np.int64)  # half-millimetre bins
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        own = np.repeat(fn[idx], 4, axis=0)
        sums = np.zeros((int(inv.max()) + 1, 3))
        np.add.at(sums, inv, own)
        n = sums[inv]
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        bent = (n * own).sum(1) < 0.5  # a seam, not a rounded surface: keep the face normal
        n[bent] = own[bent]
        vn = vn.copy()
        vn[idx] = n.reshape(-1, 4, 3)
    return vn


def entity_vertices(ent) -> np.ndarray:
    """Vertex records (N*4,) of an entity in world coordinates."""
    from openfleet.vision.render import _seed

    verts = np.asarray(ent.verts, float)
    n = len(verts)
    fn = face_normals(verts)
    origin, u, v, ext = shading.face_frames(verts, fn)
    rel = verts - origin[:, None, :]
    out = np.zeros((n, 4), VERTEX)
    out["pos"] = verts
    out["nrm"] = vertex_normals(verts, fn, ent.smooth)
    out["fn"] = fn[:, None, :]
    out["col"] = shading.SRGB_TO_LINEAR[np.clip(np.rint(ent.colors), 0, 255).astype(np.intp)][:, None, :]
    out["ab"][..., 0] = np.einsum("fkc,fc->fk", rel, u)
    out["ab"][..., 1] = np.einsum("fkc,fc->fk", rel, v)
    out["ext"] = ext[:, None, :]
    av = np.abs(u[:, 2]) < np.abs(v[:, 2])
    up = np.where(av, v[:, 2], u[:, 2])
    out["flag"][..., 0] = av[:, None]
    out["flag"][..., 1] = np.where(up < 0, -1.0, 1.0)[:, None]
    if ent.smooth is not None:
        out["flag"][..., 2] = ent.smooth[:, None]
    mats = ent.mats if ent.mats is not None else np.zeros(n, np.int64)
    seeds = (np.arange(n, dtype=np.int64) * 7919 + _seed(ent.id)) & 0x3FFFFFFF
    out["ms"][..., 0] = mats[:, None]
    out["ms"][..., 1] = seeds[:, None]
    return out.reshape(-1)


def _rot_z(a: np.ndarray, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    out = a.copy()
    out[..., 0] = c * a[..., 0] - s * a[..., 1]
    out[..., 1] = s * a[..., 0] + c * a[..., 1]
    return out


class _Dynamic:
    """Vertex records of moving entities, cached per local mesh (rotation-invariant parts)."""

    def __init__(self, capacity: int = 4000) -> None:
        self.cache: OrderedDict[int, tuple] = OrderedDict()
        self.capacity = capacity

    def records(self, ents) -> np.ndarray:
        parts, thetas, positions = [], [], []
        for e in ents:
            key = id(e.colors)
            hit = self.cache.get(key)
            if hit is None or hit[0] is not e.colors or hit[1] != e.id or len(hit[2]) != 4 * len(e.verts):
                rec = entity_vertices(e)
                th = e.pose.theta
                rec["nrm"] = _rot_z(rec["nrm"], -th)
                rec["fn"] = _rot_z(rec["fn"], -th)
                hit = (e.colors, e.id, rec)
                self.cache[key] = hit
                if len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(key)
            parts.append(hit[2])
            positions.append(e.verts.reshape(-1, 3))
            thetas.append(e.pose.theta)
        if not parts:
            return np.zeros(0, VERTEX)
        out = np.concatenate(parts)
        out["pos"] = np.concatenate(positions)
        th = np.repeat(np.array(thetas), [len(p) for p in parts])
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        for f in ("nrm", "fn"):
            v = out[f]
            x, y = v[:, 0:1].copy(), v[:, 1:2].copy()
            v[:, 0:1] = c * x - s * y
            v[:, 1:2] = s * x + c * y
        return out


def _quad_indices(n_quads: int) -> np.ndarray:
    base = (np.arange(n_quads, dtype=np.uint32) * 4)[:, None]
    return (base + np.array([0, 1, 2, 0, 2, 3], np.uint32)).reshape(-1)


# ---------------------------------------------------------------------- per-plant resources
class _Plant:
    """Textures and static geometry of one `shading.PlantLights` (uploaded once)."""

    def __init__(
        self, plant: shading.PlantLights, floor_tex: np.ndarray, finish: np.ndarray, floor_res: float, static
    ) -> None:
        import moderngl

        ctx = _ctx()
        self.plant = plant
        self.static_key = tuple(id(e) for e in static[:4]) + (len(static),)
        # floor: sRGB albedo, mipmapped and anisotropic (no shimmer at a distance)
        h, w = floor_tex.shape[:2]
        self.floor = ctx.texture(
            (w, h), 3, np.ascontiguousarray(floor_tex).tobytes(), alignment=1, internal_format=0x8C41
        )
        self.floor.build_mipmaps()
        self.floor.anisotropy = 8.0
        self.finish = ctx.texture((w, h), 4, np.ascontiguousarray(finish).tobytes(), alignment=1)
        self.finish.build_mipmaps()
        self.finish.anisotropy = 8.0
        self.floor_res = floor_res
        rt = np.ascontiguousarray(plant.roof_tex, np.float32)
        self.roof = ctx.texture((rt.shape[1], rt.shape[0]), 3, rt.tobytes(), dtype="f4")
        self.roof.build_mipmaps()
        self.roof.anisotropy = 8.0

        def layers(a: np.ndarray):
            a = np.ascontiguousarray(a, np.float32)
            t = ctx.texture_array((a.shape[2], a.shape[1], a.shape[0]), 1, a.tobytes(), dtype="f4")
            t.repeat_x = t.repeat_y = False
            return t

        self.occ = layers(plant.occ)
        self.wide = layers(plant.wide)
        g = np.ascontiguousarray(plant.grid, np.float32)  # (L, GH, GW, 6)
        self.grid_a = ctx.texture3d(
            (g.shape[2], g.shape[1], g.shape[0]), 3, np.ascontiguousarray(g[..., 0:3]).tobytes(), dtype="f4"
        )
        self.grid_b = ctx.texture3d(
            (g.shape[2], g.shape[1], g.shape[0]), 3, np.ascontiguousarray(g[..., 3:6]).tobytes(), dtype="f4"
        )
        for t in (self.roof, self.floor, self.finish, self.occ, self.wide, self.grid_a, self.grid_b):
            t.repeat_x = t.repeat_y = False
        for t in (self.grid_a, self.grid_b):
            t.repeat_z = False
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        recs = (
            np.concatenate([entity_vertices(e) for e in static if len(e.verts)])
            if static
            else np.zeros(0, VERTEX)
        )
        self.n_static = len(recs) // 4
        self.static_vbo = ctx.buffer(recs.tobytes() if len(recs) else b"\0" * VERTEX.itemsize)
        self.static_ibo = ctx.buffer(_quad_indices(max(1, self.n_static)).tobytes())
        self.dynamic = _Dynamic()
        self.dyn_vbo = None
        self.dyn_ibo = None
        self.dyn_cap = 0
        self.vaos: dict = {}

    def vao(self, prog_name: str, prog, which: str, ctx):
        key = (prog_name, which, self.dyn_cap if which == "dyn" else 0)
        if key not in self.vaos:
            vbo, ibo = (
                (self.static_vbo, self.static_ibo) if which == "static" else (self.dyn_vbo, self.dyn_ibo)
            )
            if prog_name == "depth":
                content = [(vbo, f"3f 3f {VERTEX.itemsize - 24}x", "in_pos", "in_nrm")]
            elif prog_name == "height":
                content = [(vbo, f"3f {VERTEX.itemsize - 12}x", "in_pos")]
            else:
                content = [(vbo, _FORMAT, *_ATTRS)]
            self.vaos[key] = ctx.vertex_array(prog, content, index_buffer=ibo, index_element_size=4)
        return self.vaos[key]

    def upload_dynamic(self, recs: np.ndarray, ctx) -> int:
        n = len(recs) // 4
        if n > self.dyn_cap:
            cap = max(1024, int(n * 1.5))
            for k in [k for k in self.vaos if k[1] == "dyn"]:
                self.vaos.pop(k).release()
            if self.dyn_vbo is not None:
                self.dyn_vbo.release()
                self.dyn_ibo.release()
            self.dyn_vbo = ctx.buffer(reserve=cap * 4 * VERTEX.itemsize, dynamic=True)
            self.dyn_ibo = ctx.buffer(_quad_indices(cap).tobytes())
            self.dyn_cap = cap
        if n:
            self.dyn_vbo.write(recs.tobytes())
        return n


def _plant_resources(scene) -> _Plant:
    from openfleet.vision.render import DEFAULT_FINISH, FLOOR_RES

    plants = _state["plants"]
    plant = scene.plant
    static = [e for e in scene.entities if e.pose is None]
    key = id(plant)
    res = plants.get(key)
    if res is not None and (
        res.plant is not plant or res.static_key != tuple(id(e) for e in static[:4]) + (len(static),)
    ):
        plants.pop(key)
        res = None
    if res is None:
        floor = scene.shaded_floor or scene.floor
        finish = floor.finish
        if finish is None:
            finish = np.broadcast_to(DEFAULT_FINISH, (*floor.texture.shape[:2], 4))
        res = _Plant(plant, floor.texture, finish, FLOOR_RES, static)
        plants[key] = res
        while len(plants) > 3:
            plants.popitem(last=False)
    plants.move_to_end(key)
    return res


# ---------------------------------------------------------------------- per-size frame buffers
class _Frame:
    def __init__(self, w: int, h: int) -> None:
        ctx = _ctx()
        self.w, self.h = w, h
        self.msaa = ctx.framebuffer(
            [ctx.renderbuffer((w, h), 4, samples=SAMPLES, dtype="f2")],
            ctx.depth_renderbuffer((w, h), samples=SAMPLES),
        )
        self.hdr = self._tex(w, h, linear=True)  # sampled between texels by the lens pass
        self.hdr_fbo = ctx.framebuffer([self.hdr])
        self.tmp = [self._tex(w, h), self._tex(w, h)]
        self.tmp_fbo = [ctx.framebuffer([t]) for t in self.tmp]
        rw, rh = max(1, w // 2), max(1, h // 2)
        self.refl_raw = self._tex(rw, rh)
        self.refl_fbo = ctx.framebuffer([self.refl_raw], ctx.depth_renderbuffer((rw, rh)))
        self.refl = self._tex(rw, rh, linear=True)  # smeared vertically
        self.refl_blur_fbo = ctx.framebuffer([self.refl])
        self.refl_sharp = self._tex(rw, rh, linear=True)  # smeared a little (smooth floors)
        self.refl_sharp_fbo = ctx.framebuffer([self.refl_sharp])
        # SSAO at half resolution from a depth + normal pre-pass at full resolution
        self.depth = ctx.depth_texture((w, h))
        self.depth.filter = (_nearest(), _nearest())
        self.depth.compare_func = ""  # read depth values, not comparisons
        self.nrm = self._tex(w, h)
        self.depth_fbo = ctx.framebuffer([self.nrm], self.depth)
        self.ao = [self._tex(rw, rh, linear=True, comps=1), self._tex(rw, rh, linear=True, comps=1)]
        self.ao_fbo = [ctx.framebuffer([t]) for t in self.ao]
        qw, qh = max(1, w // 4), max(1, h // 4)
        self.quarter = [self._tex(qw, qh, linear=True) for _ in range(4)]
        self.quarter_fbo = [ctx.framebuffer([t]) for t in self.quarter]
        self.stats = ctx.texture((1, 1), 4, dtype="f4")
        self.stats_fbo = ctx.framebuffer([self.stats])
        self.out = ctx.texture((w, h), 4)
        self.out_fbo = ctx.framebuffer([self.out])

    @staticmethod
    def _tex(w: int, h: int, linear: bool = False, comps: int = 4):
        import moderngl

        t = _ctx().texture((w, h), comps, dtype="f2")
        t.filter = (moderngl.LINEAR, moderngl.LINEAR) if linear else (moderngl.NEAREST, moderngl.NEAREST)
        t.repeat_x = t.repeat_y = False
        return t


class _DynOcc:
    """Per-frame overhead occlusion of moving actors around the camera, on the GPU."""

    def __init__(self) -> None:
        import moderngl

        ctx = _ctx()
        n = int(2 * shading.DYN_HALF / shading.DYN_RES)
        self.n = n
        self.height = ctx.texture((n, n), 1, dtype="f4")
        self.height.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.height_fbo = ctx.framebuffer([self.height])

        def pair():
            ts = [ctx.texture((n, n), 4, dtype="f2") for _ in range(2)]
            for t in ts:
                t.filter = (moderngl.LINEAR, moderngl.LINEAR)
                t.repeat_x = t.repeat_y = False
            return ts, ctx.framebuffer(ts)

        self.tmp, self.tmp_fbo = pair()
        self.out, self.out_fbo = pair()


def _nearest():
    import moderngl

    return moderngl.NEAREST


def _frame(w: int, h: int) -> _Frame:
    frames = _state["frames"]
    if (w, h) not in frames:
        frames[(w, h)] = _Frame(w, h)
    return frames[(w, h)]


# ---------------------------------------------------------------------- camera
def camera_matrices(cam, intr) -> tuple[np.ndarray, np.ndarray]:
    """(view, mvp) 4x4 for an OpenCV camera; image row v lands on framebuffer row v, so the
    framebuffer reads back top row first."""
    from openfleet.vision.camera_model import camera_rotation

    rot = camera_rotation(cam.yaw, cam.pitch, cam.roll)
    centre = np.array([cam.x, cam.y, cam.z])
    view = np.eye(4)
    view[:3, :3] = rot
    view[:3, 3] = -rot @ centre
    w, h, near, far = intr.width, intr.height, shading_near(), FAR
    proj = np.zeros((4, 4))
    proj[0, 0] = 2 * intr.fx / w
    proj[0, 2] = (2 * intr.cx + 1) / w - 1
    proj[1, 1] = 2 * intr.fy / h
    proj[1, 2] = (2 * intr.cy + 1) / h - 1
    proj[2, 2] = (far + near) / (far - near)
    proj[2, 3] = -2 * far * near / (far - near)
    proj[3, 2] = 1.0
    return view, proj @ view


def shading_near() -> float:
    from openfleet.vision.render import NEAR

    return NEAR


def _mat(prog, name: str, m: np.ndarray) -> None:
    u = prog.get(name, None)
    if u is not None:
        u.write(np.ascontiguousarray(m.T, np.float32).tobytes())


def _set(prog, name: str, value) -> None:
    u = prog.get(name, None)
    if u is not None:
        u.value = value


def _write(prog, name: str, arr) -> None:
    u = prog.get(name, None)
    if u is not None:  # the driver drops array elements past the last one the shader uses
        flat = np.ascontiguousarray(arr, np.float32).ravel()
        u.write(flat[: u.array_length * u.dimension].tobytes())


def _empty(prog):
    """Vertex array without buffers (full-screen triangles, planes from gl_VertexID)."""
    vaos = _state.setdefault("empty", {})
    if id(prog) not in vaos:
        vaos[id(prog)] = _ctx().vertex_array(prog, [])
    return vaos[id(prog)]


# ---------------------------------------------------------------------- frame
def _dynamic_occlusion(res: _Plant, n_dyn: int, cam) -> tuple[tuple[float, float], _DynOcc]:
    """Soft overhead occlusion layers of the moving actors in a window ahead of the camera
    (as `PlantLights.dynamic_occlusion`, from the real geometry instead of convex hulls)."""
    import moderngl

    ctx = _ctx()
    if _state.get("dynocc") is None:
        _state["dynocc"] = _DynOcc()
    d = _state["dynocc"]
    ahead = (cam.x + 6.0 * math.cos(cam.yaw), cam.y + 6.0 * math.sin(cam.yaw))
    origin = (
        math.floor((ahead[0] - shading.DYN_HALF) / shading.DYN_RES) * shading.DYN_RES,
        math.floor((ahead[1] - shading.DYN_HALF) / shading.DYN_RES) * shading.DYN_RES,
    )
    ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
    d.height_fbo.use()
    d.height_fbo.clear(0.0, 0.0, 0.0, 0.0)
    if n_dyn:
        prog = _program("height", _HEIGHT_VS, _HEIGHT_FS)
        _set(prog, "win", (origin[0], origin[1], d.n * shading.DYN_RES))
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        ctx.blend_equation = moderngl.MAX
        res.vao("height", prog, "dyn", ctx).render(moderngl.TRIANGLES, vertices=6 * n_dyn)
        ctx.blend_equation = moderngl.FUNC_ADD
        ctx.disable(moderngl.BLEND)
    sigma = shading.DYN_SIGMA / shading.DYN_RES
    radius = int(math.ceil(4 * sigma))
    hp = _program("dyn_h", _FULL_VS, _DYN_H_FS)
    d.height.use(location=0)
    _set(hp, "height", 0)
    _write(hp, "layer_z", shading.OCC_LAYERS[: shading.DYN_LAYERS])
    _set(hp, "sigma", sigma)
    _set(hp, "radius", radius)
    d.tmp_fbo.use()
    _empty(hp).render(moderngl.TRIANGLES, vertices=3)
    vp = _program("dyn_v", _FULL_VS, _DYN_V_FS)
    d.tmp[0].use(location=0)
    d.tmp[1].use(location=1)
    _set(vp, "src0", 0)
    _set(vp, "src1", 1)
    _set(vp, "sigma", sigma)
    _set(vp, "radius", radius)
    _set(vp, "spread", 1.6)  # many lamps: the shadow reaches a little beyond the footprint
    d.out_fbo.use()
    _empty(vp).render(moderngl.TRIANGLES, vertices=3)
    return origin, d


def render_sensor(scene, cam, intr, look: shading.Shading, effects, rng: np.random.Generator) -> np.ndarray:
    """Camera frame (uint8 BGR, intr.height x intr.width) of the shaded renderer on the GPU.

    `effects` is a `render.Effects` at this resolution; the noise seed is drawn from `rng`
    like `shading.sensor` does."""
    with _lock:
        return _render(scene, cam, intr, look, effects, rng)


def _render(scene, cam, intr, look, effects, rng) -> np.ndarray:
    import moderngl

    ctx = _ctx()
    plant = scene.plant
    res = _plant_resources(scene)
    fr = _frame(intr.width, intr.height)
    w, h = intr.width, intr.height
    view, mvp = camera_matrices(cam, intr)
    eye = (float(cam.x), float(cam.y), float(cam.z))

    moving = [e for e in scene.entities if e.pose is not None and len(e.verts)]
    n_dyn = res.upload_dynamic(res.dynamic.records(moving), ctx)
    dyn_origin, dyn = _dynamic_occlusion(res, n_dyn, cam)

    p = plant.vector(look)
    haze = p[shading.P_HAZE_COL : shading.P_HAZE_COL + 3]
    spec = np.zeros((18, 2), np.float32)
    spec[: len(shading.MAT_SPEC)] = shading.MAT_SPEC
    layer_z = np.zeros(12, np.float32)
    layer_z[: len(shading.OCC_LAYERS)] = shading.OCC_LAYERS

    geom = _program("geom", _GEOM_VS, _GEOM_FS)
    roof = _program("roof", _PLANE_VS, _ROOF_FS)
    floor = _program("floor", _PLANE_VS, _FLOOR_FS)
    units = {
        "occ_tex": res.occ, "wide_tex": res.wide, "dyn0": dyn.out[0], "dyn1": dyn.out[1], "grid_a": res.grid_a,
        "grid_b": res.grid_b, "roof_tex": res.roof, "floor_tex": res.floor, "refl_tex": fr.refl,
        "ssao_tex": fr.ao[0], "finish_tex": res.finish, "refl_sharp": fr.refl_sharp,
    }  # fmt: skip
    for prog in (geom, roof, floor):
        _write(prog, "P", p)
        _write(prog, "mat_spec", spec)
        _write(prog, "layer_z", layer_z)
        _set(prog, "occ_geo", (plant.occ_origin[0], plant.occ_origin[1], plant.occ_res))
        _set(prog, "wide_geo", (plant.wide_origin[0], plant.wide_origin[1], plant.wide_res))
        _set(prog, "dyn_geo", (dyn_origin[0], dyn_origin[1], shading.DYN_RES))
        _set(prog, "occ_n", int(plant.occ.shape[0]))
        _set(prog, "eye", eye)
        _set(prog, "frame_size", (float(w), float(h)))
        _set(prog, "ceil_res", float(shading.CEIL_RES))
        _set(prog, "floor_res", float(res.floor_res))
        for i, name in enumerate(units):
            _set(prog, name, i)
    for i, tex in enumerate(units.values()):
        tex.use(location=i)

    roof_rect = (0.0, 0.0, plant.width, plant.height)
    m = FLOOR_MARGIN
    floor_rect = (-m, -m, plant.width + m, plant.height + m)
    empty = _empty(roof)
    empty_floor = _empty(floor)

    def draw_geometry(prog, mirror: int) -> None:
        _set(prog, "mirror", mirror)
        if res.n_static:
            res.vao("geom", prog, "static", ctx).render(moderngl.TRIANGLES, vertices=6 * res.n_static)
        if n_dyn:
            res.vao("geom", prog, "dyn", ctx).render(moderngl.TRIANGLES, vertices=6 * n_dyn)

    def draw_roof(mirror: int) -> None:
        _set(roof, "mirror", mirror)
        _set(roof, "plane_z", float(plant.roof))
        _set(roof, "rect", roof_rect)
        empty.render(moderngl.TRIANGLE_FAN, vertices=4)

    ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
    # 1. depth + normals for SSAO
    dprog = _program("depth", _DEPTH_VS, _DEPTH_FS)
    dplane = _program("depth_plane", _DEPTH_PLANE_VS, _DEPTH_FS)
    for prog in (dprog, dplane):
        _mat(prog, "mvp", mvp)
    fr.depth_fbo.use()
    fr.depth_fbo.clear(0.0, 0.0, 1.0, 1.0, depth=1.0)
    ctx.front_face = "cw"
    if res.n_static:
        res.vao("depth", dprog, "static", ctx).render(moderngl.TRIANGLES, vertices=6 * res.n_static)
    if n_dyn:
        res.vao("depth", dprog, "dyn", ctx).render(moderngl.TRIANGLES, vertices=6 * n_dyn)
    ctx.disable(moderngl.CULL_FACE)
    _set(dplane, "rect", floor_rect)
    _empty(dplane).render(moderngl.TRIANGLE_FAN, vertices=4)
    ctx.disable(moderngl.DEPTH_TEST)  # full-screen passes: no depth test, no culling
    ssao = _program("ssao", _FULL_VS, _SSAO_FS)
    fr.depth.use(location=0)
    fr.nrm.use(location=1)
    _set(ssao, "depth_tex", 0)
    _set(ssao, "nrm_tex", 1)
    _mat(ssao, "view", view)
    _set(ssao, "intr", (intr.fx, intr.fy, intr.cx, intr.cy))
    _set(ssao, "full", (float(w), float(h)))
    _set(ssao, "target", (float(fr.ao[1].width), float(fr.ao[1].height)))
    _set(ssao, "near", shading_near())
    _set(ssao, "far", FAR)
    _set(ssao, "radius", SSAO_RADIUS)
    _set(ssao, "strength", SSAO_STRENGTH)
    fr.ao_fbo[1].use()
    _empty(ssao).render(moderngl.TRIANGLES, vertices=3)
    blur = _program("blur4", _FULL_VS, _BLUR4_FS)
    fr.ao[1].use(location=0)
    _set(blur, "src", 0)
    fr.ao_fbo[0].use()
    _empty(blur).render(moderngl.TRIANGLES, vertices=3)
    for i, tex in enumerate(units.values()):  # the SSAO passes used the first units
        tex.use(location=i)
    ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

    # 2. the scene mirrored in the floor (half resolution, no SSAO)
    for prog in (geom, roof):
        _mat(prog, "mvp", mvp)
        _set(prog, "use_ssao", 0)
    fr.refl_fbo.use()
    fr.refl_fbo.clear(*(haze * 0.5), 1.0, depth=1.0)
    ctx.front_face = "ccw"
    draw_geometry(geom, 1)
    ctx.disable(moderngl.CULL_FACE)
    draw_roof(1)
    ctx.disable(moderngl.DEPTH_TEST)
    gauss = _program("gauss", _FULL_VS, _GAUSS_FS)
    fr.refl_raw.use(location=0)
    _set(gauss, "src", 0)
    _set(gauss, "dir", (0.0, 1.0))
    for frac, fbo in ((REFL_SIGMA, fr.refl_blur_fbo), (REFL_SHARP, fr.refl_sharp_fbo)):
        sig = frac * fr.refl.height
        _set(gauss, "sigma", float(sig))
        _set(gauss, "radius", int(math.ceil(3 * sig)))
        fbo.use()
        _empty(gauss).render(moderngl.TRIANGLES, vertices=3)
    fr.refl.use(location=list(units).index("refl_tex"))
    fr.refl_sharp.use(location=list(units).index("refl_sharp"))
    ctx.enable(moderngl.DEPTH_TEST)

    # 3. main pass, 4x MSAA
    for prog in (geom, roof, floor):
        _set(prog, "use_ssao", 1)
    _mat(floor, "mvp", mvp)
    fr.msaa.use()
    fr.msaa.clear(*(haze * 0.5), 1.0, depth=1.0)
    _set(floor, "mirror", 0)
    _set(floor, "plane_z", 0.0)
    _set(floor, "rect", floor_rect)
    empty_floor.render(moderngl.TRIANGLE_FAN, vertices=4)
    draw_roof(0)
    ctx.enable(moderngl.CULL_FACE)
    ctx.front_face = "cw"
    draw_geometry(geom, 0)
    ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
    ctx.copy_framebuffer(fr.hdr_fbo, fr.msaa)

    # 4. camera: bloom, optical and motion blur, tone curve, vignette, noise
    full_vs = _FULL_VS

    def run(prog, fbo, **uniforms) -> None:
        for i, (name, value) in enumerate(uniforms.items()):
            if hasattr(value, "use"):
                value.use(location=i)
                _set(prog, name, i)
            else:
                _set(prog, name, value)
        fbo.use()
        _empty(prog).render(moderngl.TRIANGLES, vertices=3)

    src = fr.hdr
    which = 0
    aberration = float(getattr(effects, "aberration", 0.0))
    stats = fr.stats  # 1 x 1: mean bright light (rgb) and mean log luminance (a)
    if look.bloom > 0 or look.glare > 0 or look.auto_exposure > 0:
        run(_program("bright", full_vs, _BRIGHT_FS), fr.quarter_fbo[0], src=fr.hdr, factor=4)
        run(_program("mean", full_vs, _MEAN_FS), fr.stats_fbo, src=fr.quarter[0])
    if look.bloom > 0:
        gauss = _program("gauss", full_vs, _GAUSS_FS)
        for sigma, out in ((0.8, 1), (2.5, 3)):
            r = int(math.ceil(4 * sigma))
            run(gauss, fr.quarter_fbo[2], src=fr.quarter[0], dir=(1.0, 0.0), sigma=sigma, radius=r)
            run(gauss, fr.quarter_fbo[out], src=fr.quarter[2], dir=(0.0, 1.0), sigma=sigma, radius=r)
    if look.bloom > 0 or look.glare > 0 or abs(aberration) > 1e-6:
        run(
            _program("lens", full_vs, _LENS_FS), fr.tmp_fbo[which], src=src, glow1=fr.quarter[1],
            glow2=fr.quarter[3], stats=stats, bloom=float(look.bloom * 0.5), glare=float(look.glare),
            aberration=aberration,
        )  # fmt: skip
        src, which = fr.tmp[which], 1 - which
    if effects.blur_sigma > 0.05:
        gauss = _program("gauss", full_vs, _GAUSS_FS)
        s = float(effects.blur_sigma)
        r = int(math.ceil(4 * s))
        run(gauss, fr.tmp_fbo[which], src=src, dir=(1.0, 0.0), sigma=s, radius=r)
        src, which = fr.tmp[which], 1 - which
        run(gauss, fr.tmp_fbo[which], src=src, dir=(0.0, 1.0), sigma=s, radius=r)
        src, which = fr.tmp[which], 1 - which
    if effects.motion_blur > 1:
        run(_program("box", full_vs, _BOX_FS), fr.tmp_fbo[which], src=src, width=int(effects.motion_blur))
        src, which = fr.tmp[which], 1 - which
    curve = shading.sensor_curve(effects.gain, effects.gamma).astype(np.float32)
    curve_tex = ctx.texture((len(curve), 1), 1, curve.tobytes(), dtype="f4")
    curve_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    seed = int(rng.integers(1 << 30))
    run(
        _program("tone", full_vs, _TONE_FS), fr.out_fbo, src=src, curve=curve_tex, stats=stats,
        exposure=float(look.exposure), auto_exposure=float(look.auto_exposure),
        vignette=float(effects.vignette), noise=float(effects.noise_sigma),
        saturation=float(getattr(effects, "saturation", 1.0)), seed=seed,
    )  # fmt: skip
    curve_tex.release()
    data = fr.out_fbo.read(components=3, alignment=1)
    return np.frombuffer(data, np.uint8).reshape(h, w, 3).copy()
