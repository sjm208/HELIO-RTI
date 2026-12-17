"""Which relight model a capture can carry, and a virtual dome where it cannot.

RTI fits each pixel's brightness as a function of the light's direction: PTM
with 6 terms, HSH with 9.  A fit needs spare photographs to average away noise,
shadows and highlights - about 12 for PTM and 20 for HSH - and lights at more than one
height, or the terms that depend only on the light's height cannot be told
apart.  A copy stand with eight lamps in one ring has neither.

This module

* measures a set of lights: how many, at how many heights, the widest gap round
  the compass, and how well each basis is pinned down (:func:`light_spread`);
* decides, per basis, whether the photographs alone carry it
  (:func:`needs_dome`, :func:`summary`);
* gives a steadied projector for a basis the lights only just carry: plain
  least squares when they pin it down, ridge-regularised otherwise, the
  constant term left free (:func:`stable_projector`); and
* fills the gaps with a virtual dome (:func:`fit`): each pixel is modelled from
  the photometric-stereo normals as a matte part, a shine and an ambient term,
  fitted to the real photographs; the model is lit from about sixty virtual
  lamps in four rings and overhead; near a real lamp the virtual picture takes
  on that photograph's own departure from the model (its cast shadows and
  reflections), far from any it is the model alone; and the basis is fitted
  to the real and the virtual pictures together, the real ones weighted more.

Everything is linear in the photographs once the normals are known, works on a
strip of pixels at a time and keeps no virtual picture, so a 100-megapixel
capture costs no more memory than the plain fit.  :func:`leave_one_out`
measures how well a fit predicts a photograph it was not given.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

PTM_TERMS, HSH_TERMS = 6, 9
WANTED = {6: 12, 9: 20}        # photographs a fit from the photographs alone wants (PTM, HSH):
                               # measured on a known surface, below these the dome predicts unseen
                               # lights better, above them the photographs alone do
COND_LIMIT = 1e3               # largest/smallest singular value a plain fit is trusted to
RING_GAP_DEG = 8.0             # lights closer in height than this share a height
AZ_GAP_DEG = 120.0             # a wider gap round the compass leaves a side unlit
SHINE_POWER = 24.0             # the model's highlight sharpness (Blinn-Phong exponent)
NEAR_DEG = 15.0                # how far a real photograph's own detail reaches
REAL_WEIGHT = 3.0              # a real photograph counts this many virtual ones
DOME_RINGS = ((15.0, 16), (30.0, 16), (50.0, 14), (70.0, 10))
SETTINGS = ("auto", "always", "never")


# ── bases ────────────────────────────────────────────────────────────

def ptm_basis(L: np.ndarray) -> np.ndarray:
    """(n, 6): Malzbender's biquadratic, in the order Helio stores it."""
    U, V = L[:, 0], L[:, 1]
    return np.stack([U * U, V * V, U * V, U, V, np.ones_like(U)], axis=1)


def hsh_basis(L: np.ndarray) -> np.ndarray:
    """(n, 9): the grey HSH Helio stores (helio.core.processing)."""
    U, V, Z = L[:, 0], L[:, 1], L[:, 2]
    return np.stack([np.ones_like(U), U, V, Z, U * V, U * Z, V * Z, U * U - V * V,
                     3 * Z * Z - 1], axis=1)


PTM_CONSTANT, HSH_CONSTANT = 5, 0      # the term a ridge leaves free


def _unit(L) -> np.ndarray:
    L = np.asarray(L, np.float64)[:, :3]
    return L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-12)


def _usable(L) -> np.ndarray:
    L = np.asarray(L, np.float64)
    return np.isfinite(L).all(axis=1) & (L[:, 2] > 0) if len(L) else np.zeros(0, bool)


# ── the lights ───────────────────────────────────────────────────────

def light_spread(L) -> dict:
    """n, heights (distinct elevations, 8° apart), the widest compass gap (°),
    the elevations' range, and each basis's condition number."""
    L = np.asarray(L, np.float64)
    ok = _usable(L)
    U = _unit(L[ok]) if ok.any() else np.zeros((0, 3))
    n = len(U)
    if n == 0:
        return dict(n=0, heights=0, az_gap=360.0, el_min=0.0, el_max=0.0,
                    cond_ptm=math.inf, cond_hsh=math.inf)
    el = np.degrees(np.arcsin(np.clip(U[:, 2], -1, 1)))
    s = np.sort(el)
    heights = 1 + int((np.diff(s) > RING_GAP_DEG).sum())
    flat = np.hypot(U[:, 0], U[:, 1]) > 0.05          # overhead lamps have no bearing
    az = np.sort(np.degrees(np.arctan2(U[flat, 0], U[flat, 1])) % 360) if flat.any() else np.zeros(0)
    if len(az) >= 2:
        gaps = np.diff(np.concatenate([az, [az[0] + 360.0]]))
        az_gap = float(gaps.max())
    else:
        az_gap = 360.0

    def cond(A):
        if len(A) < A.shape[1]:
            return math.inf
        sv = np.linalg.svd(A, compute_uv=False)
        return float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
    return dict(n=n, heights=heights, az_gap=az_gap, el_min=float(s[0]), el_max=float(s[-1]),
                cond_ptm=cond(ptm_basis(U)), cond_hsh=cond(hsh_basis(U)))


def _want(terms: int) -> int:
    return WANTED.get(terms, 2 * terms + 2)


def carried(L, terms: int, spread: dict | None = None) -> tuple[bool, str]:
    """Whether the photographs alone carry a *terms*-term basis; why not, in words."""
    sp = spread or light_spread(L)
    need = _want(terms)
    if sp["n"] < need:
        return False, f"{sp['n']} light{'s' if sp['n'] != 1 else ''}; about {need} wanted"
    if sp["az_gap"] > AZ_GAP_DEG:
        return False, f"a gap of {sp['az_gap']:.0f}° round the compass"
    if terms >= HSH_TERMS and sp["heights"] < 2:
        return False, "every light at one height"
    c = sp["cond_hsh"] if terms >= HSH_TERMS else sp["cond_ptm"]
    if not c < COND_LIMIT:
        return False, "the lights too alike to pin the terms down"
    return True, ""


def needs_dome(L, terms: int, setting: str = "auto", spread: dict | None = None) -> bool:
    if setting == "never":
        return False
    if setting == "always":
        return True
    return not carried(L, terms, spread)[0]


def summary(L, setting: str = "auto") -> dict:
    """What the relight will be made from, for the inspector, the read-me and the paradata."""
    sp = light_spread(L)
    ptm_ok, ptm_why = carried(L, PTM_TERMS, sp)
    hsh_ok, hsh_why = carried(L, HSH_TERMS, sp)
    ptm_dome = needs_dome(L, PTM_TERMS, setting, sp)
    hsh_dome = needs_dome(L, HSH_TERMS, setting, sp)
    if hsh_ok:
        tier = "hsh"
    elif ptm_ok:
        tier = "ptm"
    else:
        tier = "shape"
    lights = (f"{sp['n']} light{'s' if sp['n'] != 1 else ''} at {sp['heights']} "
              f"height{'s' if sp['heights'] != 1 else ''}")
    if setting == "never":
        how = "PTM and HSH from the photographs alone (virtual dome off)"
        if not hsh_ok:
            how += f"; HSH may be noisy: {hsh_why}"
    elif not ptm_dome and not hsh_dome:
        how = "PTM and HSH from the photographs"
    elif ptm_dome and hsh_dome:
        how = ("PTM and HSH filled in with a virtual dome from the surface's shape"
               + ("" if setting == "always" else f" ({ptm_why})"))
    else:
        how = f"PTM from the photographs; HSH filled in with a virtual dome ({hsh_why})"
    return dict(setting=setting, tier=tier, lights=sp["n"], heights=sp["heights"],
                az_gap=round(sp["az_gap"], 1), ptm_dome=bool(ptm_dome), hsh_dome=bool(hsh_dome),
                ptm_ok=ptm_ok, hsh_ok=hsh_ok, text=f"{lights}: {how}.")


# ── fitting ──────────────────────────────────────────────────────────

def stable_projector(A: np.ndarray, free: int, weights=None, limit: float = COND_LIMIT) -> np.ndarray:
    """(terms, n): coefficients = P @ samples.  Weighted least squares when *A*
    pins every term down (condition number up to *limit*); otherwise a ridge
    that keeps the terms bounded and leaves the constant term (*free*) alone."""
    A = np.asarray(A, np.float64)
    W = np.ones(len(A)) if weights is None else np.asarray(weights, np.float64)
    Aw = A * np.sqrt(W)[:, None]
    sv = np.linalg.svd(Aw, compute_uv=False)
    AtA = Aw.T @ Aw
    AtW = (A * W[:, None]).T
    if len(A) >= A.shape[1] and sv[-1] > 0 and sv[0] / sv[-1] <= limit:
        return np.linalg.solve(AtA, AtW)
    lam = (sv[0] / limit) ** 2
    D = np.eye(A.shape[1])
    D[free, free] = 0.0
    return np.linalg.solve(AtA + lam * D, AtW)


def virtual_lights(rings=DOME_RINGS) -> np.ndarray:
    """(V, 3) unit lights, +Y up: rings at the given heights, alternate rings
    turned half a step, and one overhead."""
    out = []
    for i, (el, n) in enumerate(rings):
        e = math.radians(el)
        for k in range(n):
            a = 2 * math.pi * (k + 0.5 * (i % 2)) / n
            out.append((math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)))
    out.append((0.0, 0.0, 1.0))
    return np.asarray(out, np.float64)


def _solve3(G: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each pixel's 3 x 3 system G x = b, (n, 3, 3) and (n, 3, C), by the adjugate."""
    a, b_, c = G[:, 0, 0], G[:, 0, 1], G[:, 0, 2]
    e, f, i = G[:, 1, 1], G[:, 1, 2], G[:, 2, 2]
    A0, A1, A2 = e * i - f * f, c * f - b_ * i, b_ * f - c * e
    B1, B2, C2 = a * i - c * c, b_ * c - a * f, a * e - b_ * b_
    det = a * A0 + b_ * A1 + c * A2
    det = np.where(np.abs(det) > 1e-20, det, 1e-20)
    inv = np.stack([np.stack([A0, A1, A2], -1), np.stack([A1, B1, B2], -1),
                    np.stack([A2, B2, C2], -1)], -2) / det[:, None, None]
    return np.einsum("nij,njc->nic", inv, b)


def _decode(v: np.ndarray, linear: bool) -> np.ndarray:
    if linear:
        return v
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _encode(v: np.ndarray, linear: bool) -> np.ndarray:
    if linear:
        return v
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055)


class Dome:
    """The fixed part of a virtual-dome fit for one set of real lights and one basis."""

    def __init__(self, L_real, basis: Callable, free: int, *, setting: str = "auto",
                 terms: int | None = None):
        self.L = _unit(L_real)
        self.basis, self.free = basis, free
        A_r = basis(self.L)
        terms = terms or A_r.shape[1]
        self.use = needs_dome(L_real, terms, setting)
        if not self.use:
            self.V = np.zeros((0, 3))
            self.P_r = stable_projector(A_r, free)
            self.P_v = np.zeros((A_r.shape[1], 0))
            self.R = np.zeros((0, len(self.L)))
            return
        self.V = virtual_lights()
        A = np.vstack([A_r, basis(self.V)])
        W = np.concatenate([np.full(len(self.L), REAL_WEIGHT), np.ones(len(self.V))])
        P = stable_projector(A, free, W)
        self.P_r, self.P_v = P[:, :len(self.L)], P[:, len(self.L):]
        # each virtual lamp's share of each real photograph's own detail
        ang = np.degrees(np.arccos(np.clip(self.V @ self.L.T, -1, 1)))      # (V, K)
        w = np.exp(-(ang / NEAR_DEG) ** 2)
        beta = w.max(axis=1, keepdims=True)
        self.R = beta * w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        self.H_r = self._halfway(self.L)
        self.H_v = self._halfway(self.V)

    @staticmethod
    def _halfway(L):
        H = L + np.array([0.0, 0.0, 1.0])
        return H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)

    def coefficients(self, I: np.ndarray, N: np.ndarray | None, *, scale: float = 255.0,
                     linear: bool = False) -> np.ndarray:
        """(terms, n, C) from photographs *I* (K, n, C) in 0..*scale* and unit
        normals *N* (n, 3), +Y up (the lights' frame)."""
        I = np.asarray(I, np.float32)
        if not self.use:
            return np.tensordot(self.P_r.astype(np.float32), I, axes=(1, 0))
        I_v = self.virtual(I, N, scale=scale, linear=linear)
        return (np.tensordot(self.P_r.astype(np.float32), I, axes=(1, 0))
                + np.tensordot(self.P_v.astype(np.float32), I_v, axes=(1, 0)))

    def virtual(self, I: np.ndarray, N: np.ndarray, *, scale: float = 255.0,
                linear: bool = False) -> np.ndarray:
        """(V, n, C) the pictures under the virtual lamps, in 0..*scale*."""
        I = np.asarray(I, np.float32)
        n = I.shape[1]
        N = np.asarray(N, np.float32).reshape(n, 3)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)
        lin = _decode(I / scale, linear)                                  # (K, n, C)
        F_r = self._features(N, self.L, self.H_r)                         # (n, K, 3)
        # each pixel: matte, shine and ambient by least squares, a little ridge
        G = np.einsum("nki,nkj->nij", F_r, F_r)
        G += np.eye(3, dtype=np.float32)[None] * (1e-4 * (np.trace(G, axis1=1, axis2=2)[:, None, None] + 1e-6))
        b = np.einsum("nki,knc->nic", F_r, lin)
        theta = _solve3(G, b)                                             # (n, 3, C)
        theta[:, :2] = np.maximum(theta[:, :2], 0.0)                     # no negative colour or shine
        M_r = np.einsum("nki,nic->knc", F_r, theta)
        resid = lin - M_r
        F_v = self._features(N, self.V, self.H_v)
        I_v = np.einsum("nvi,nic->vnc", F_v, theta) + np.tensordot(self.R.astype(np.float32), resid, axes=(1, 0))
        return (_encode(I_v, linear) * np.float32(scale)).astype(np.float32)

    @staticmethod
    def _features(N, L, H):
        S = np.maximum(N @ L.T.astype(np.float32), 0.0)
        g = np.maximum(N @ H.T.astype(np.float32), 0.0)
        g2 = g * g
        g8 = g2 * g2
        g8 *= g8
        G = g8 * g8 * g8                                   # g ** 24 (SHINE_POWER), by squaring
        G *= S > 0
        F = np.empty(S.shape + (3,), np.float32)
        F[..., 0], F[..., 1], F[..., 2] = S, G, 1.0
        return F


def fit(I: np.ndarray, L, N: np.ndarray | None, basis: Callable, free: int, *,
        setting: str = "auto", scale: float = 255.0, linear: bool = False,
        strip: int = 65_536) -> tuple[np.ndarray, bool]:
    """(terms, n_pixels, C) coefficients for photographs *I* (K, n_pixels[, C]),
    a strip of pixels at a time, and whether the virtual dome was used.  Without
    normals the photographs alone are fitted, steadied where they need it."""
    (c, used), = fit_many(I, L, N, [(basis, free, setting)], scale=scale, linear=linear, strip=strip)
    return c, used


def fit_many(I: np.ndarray, L, N: np.ndarray | None, bases, *, scale: float = 255.0,
             linear: bool = False, strip: int = 65_536) -> list:
    """[(coefficients, dome used)] for each (basis, free, setting) in *bases*: the
    virtual pictures are made once per strip for all of them, and the strips run
    on every core."""
    from concurrent.futures import ThreadPoolExecutor
    import os
    I = np.asarray(I)
    grey = I.ndim == 2
    if grey:
        I = I[..., None]
    domes = [Dome(L, b, f, setting=st if N is not None else "never") for b, f, st in bases]
    n, C = I.shape[1], I.shape[2]
    outs = [np.empty((d.P_r.shape[0], n, C), np.float32) for d in domes]
    Nf = None if N is None else np.asarray(N, np.float32).reshape(-1, 3)
    lead = next((d for d in domes if d.use), None)
    if lead is not None:
        # the virtual lamps and their blend depend only on the real lights: one set serves all
        for d in domes:
            if d.use:
                d.V, d.R, d.H_r, d.H_v = lead.V, lead.R, lead.H_r, lead.H_v

    def run(a):
        b = min(n, a + strip)
        Ia = np.asarray(I[:, a:b], np.float32)
        Iv = lead.virtual(Ia, Nf[a:b], scale=scale, linear=linear) if lead is not None else None
        for d, out in zip(domes, outs):
            c = np.tensordot(d.P_r.astype(np.float32), Ia, axes=(1, 0))
            if d.use:
                c += np.tensordot(d.P_v.astype(np.float32), Iv, axes=(1, 0))
            out[:, a:b] = c
    starts = range(0, n, strip)
    with ThreadPoolExecutor(max_workers=max(1, min(16, (os.cpu_count() or 4)))) as ex:
        list(ex.map(run, starts))
    return [((o[..., 0] if grey else o), d.use) for o, d in zip(outs, domes)]


def leave_one_out(I: np.ndarray, L, N: np.ndarray | None, basis: Callable, free: int, *,
                  setting: str = "auto", scale: float = 255.0, linear: bool = False,
                  sample: int = 20_000, seed: int = 0) -> float | None:
    """Mean error, in steps of 255, predicting each photograph from the others,
    on a sample of pixels; None with fewer than 4 photographs."""
    I = np.asarray(I, np.float32)
    if I.ndim == 2:
        I = I[..., None]
    K, n = I.shape[:2]
    if K < 4:
        return None
    idx = np.sort(np.random.default_rng(seed).choice(n, min(sample, n), replace=False))
    Is = I[:, idx]
    Ns = None if N is None else np.asarray(N).reshape(-1, 3)[idx]
    Lu = _unit(L)
    errs = []
    for k in range(K):
        keep = np.arange(K) != k
        dome = Dome(Lu[keep], basis, free, setting=setting if Ns is not None else "never",
                    terms=basis(Lu[:1]).shape[1])
        c = dome.coefficients(Is[keep], Ns, scale=scale, linear=linear)          # (terms, s, C)
        pred = np.tensordot(basis(Lu[k:k + 1])[0].astype(np.float32), c, axes=(0, 0))
        errs.append(float(np.mean(np.abs(pred - Is[k]))) * 255.0 / scale)
    return float(np.mean(errs))
