#!/usr/bin/env python3
"""AutoMatch for DaVinci Resolve: grade clips toward a reference image.
Touches ONLY nodes labeled AM_CDL and AM_LUT. Every other node is left alone."""
import os, sys, json, time, hashlib, argparse, tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import cv2

# ---------------- CONFIG ----------------
REFERENCE    = ""                  # match image path (or --ref)
TRACKS       = [1]                 # video tracks to process
SAMPLES      = (0.25, 0.5, 0.75)   # sample points inside each clip
LUT_SIZE     = 33
STRENGTH_CDL = 0.8                 # 0..1 primary match
STRENGTH_AB  = 0.85                # 0..1 chroma match (LUT)
STRENGTH_L   = 0.5                 # 0..1 luma match (LUT)
SKIN_PROTECT = 0.6                 # 0..1 calms shifts on skin hues
MAX_START_DE = 45.0                # skip hopeless scene mismatches
MIN_GAIN     = 0.05                # demand >=5% predicted improvement
DRY_RUN      = False
WORKDIR      = Path.home() / "ResolveAutoMatch"
CDL_NODE, LUT_NODE, LOCK = "AM_CDL", "AM_LUT", "AM_LOCK"
NEUTRAL = {"Slope": "1 1 1", "Offset": "0 0 0", "Power": "1 1 1", "Saturation": "1"}
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

# ---------------- COLOR MATH ----------------
def to_lab(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb, np.float32).reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0]

def from_lab(lab):
    return cv2.cvtColor(np.ascontiguousarray(lab, np.float32).reshape(1, -1, 3), cv2.COLOR_LAB2RGB)[0]

def cdl(x, s, o, p, sat):
    y = np.clip(x * s + o, 0, 1) ** p
    l = (y * LUMA).sum(-1, keepdims=True)
    return np.clip(l + sat * (y - l), 0, 1)

def dist(a, b):  # stat distance in Lab: mean shift + spread mismatch
    A, B = to_lab(a), to_lab(b)
    return float(np.linalg.norm(A.mean(0) - B.mean(0)) + 0.5 * np.linalg.norm(A.std(0) - B.std(0)))

def fit_cdl(src, ref):  # stage 1: editable primary correction
    s_lo, s_hi = np.percentile(src, [2, 98], 0)
    r_lo, r_hi = np.percentile(ref, [2, 98], 0)
    s = np.clip((r_hi - r_lo) / np.maximum(s_hi - s_lo, 0.05), 0.4, 2.5)
    o = np.clip(r_lo - s_lo * s, -0.2, 0.2)
    mid = np.clip(np.median(np.clip(src * s + o, 0, 1), 0), 0.02, 0.98)
    p = np.clip(np.log(np.clip(np.median(ref, 0), 0.02, 0.98)) / np.log(mid), 0.6, 1.6)
    chroma = lambda q: float(np.hypot(*to_lab(q)[:, 1:].T).mean())
    sat = np.clip(chroma(ref) / max(chroma(cdl(src, s, o, p, 1.0)), 1e-3), 0.5, 1.6)
    k = STRENGTH_CDL
    return 1 + k * (s - 1), k * o, 1 + k * (p - 1), 1 + k * (sat - 1)

def lab_transfer(src, ref):  # stage 2: LUT corrects what the CDL could not
    s, r = to_lab(src), to_lab(ref)
    gain = np.clip((r.std(0) + 1e-3) / (s.std(0) + 1e-3), 0.6, 1.6)
    sm, rm = s.mean(0), r.mean(0)
    k0 = np.array([STRENGTH_L, STRENGTH_AB, STRENGTH_AB], np.float32)
    def fn(rgb):
        lab = to_lab(rgb)
        k = np.tile(k0, (len(lab), 1))
        h = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
        skin = np.exp(-((h - 55) / 25) ** 2) * (np.hypot(lab[:, 1], lab[:, 2]) > 8)
        k[:, 1:] *= (1 - SKIN_PROTECT * skin)[:, None]
        return np.clip(from_lab(lab + k * ((lab - sm) * gain + rm - lab)), 0, 1)
    return fn

def solve(src, ref):
    P = fit_cdl(src, ref)
    mid = cdl(src, *P)
    fn = lab_transfer(mid, ref)
    return P, fn, dist(src, ref), dist(fn(mid), ref)

def write_cube(path, fn, n):
    ax = np.linspace(0, 1, n, dtype=np.float32)
    lat = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).transpose(2, 1, 0, 3).reshape(-1, 3)
    with open(path, "w") as f:  # red varies fastest, per .cube spec
        f.write(f'TITLE "AutoMatch"\nLUT_3D_SIZE {n}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
        np.savetxt(f, fn(lat), fmt="%.6f")

# ---------------- IMAGE IO ----------------
def px(path, cap=40000):  # Nx3 floats, black bars masked, deterministic subsample
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None: raise IOError(f"unreadable image: {path}")
    k = 512 / max(im.shape[:2])
    if k < 1: im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    p = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255).reshape(-1, 3)
    p = p[p.max(1) > 0.012]
    if len(p) < 500: raise ValueError("frame is almost entirely black")
    if len(p) > cap: p = p[np.random.default_rng(0).choice(len(p), cap, replace=False)]
    return p

# ---------------- RESOLVE HELPERS ----------------
def cid(c):
    try: return str(c.GetUniqueId())
    except Exception: return f"{c.GetName()}@{c.GetStart()}"

def tc(n, fps, df):
    if df:
        d, m = divmod(n, 17982)
        n += 18 * d + (2 * ((m - 2) // 1798) if m > 1 else 0)
    s = n // fps
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}{';' if df else ':'}{n % fps:02d}"

def grab(c, frac, X):
    a, b = c.GetStart(), c.GetEnd()
    X.tl.SetCurrentTimecode(tc(int(a + (b - a - 1) * frac), X.fps, X.df))
    cur = X.tl.GetCurrentVideoItem()
    if not cur or cid(cur) != cid(c): return None  # playhead landed on another clip
    out = str(X.tmp / f"{abs(hash((cid(c), frac)))}.png")
    return out if X.proj.ExportCurrentFrameAsStill(out) and os.path.exists(out) else None

def nodes(c):
    try: g = c.GetNodeGraph()
    except TypeError: g = c.GetNodeGraph(1)
    return g, {g.GetNodeLabel(i): i for i in range(1, g.GetNumNodes() + 1)}

def fmt(P):
    s, o, p, sat = P
    j = lambda v: " ".join(f"{x:.5f}" for x in v)
    return {"Slope": j(s), "Offset": j(o), "Power": j(p), "Saturation": f"{sat:.4f}"}

def set_nodes(c, g, idx, st):
    a = c.SetCDL({"NodeIndex": str(idx["cdl"]), **st["cdl"]})
    b = g.SetLUT(idx["lut"], st["lut"])
    return bool(a and b)

def load_state():
    try: return json.loads((WORKDIR / "state.json").read_text())
    except Exception: return {}

def save_state(s):
    t = WORKDIR / "state.json.tmp"
    t.write_text(json.dumps(s, indent=1)); os.replace(t, WORKDIR / "state.json")

# ---------------- PER-CLIP PIPELINE ----------------
def process(c, X):
    name, key = c.GetName(), cid(c)
    row = lambda st, msg="": {"clip": name, "status": st, "note": msg}
    if c.GetMediaPoolItem() is None or c.GetClipEnabled() is False:
        return row("skip", "generator or disabled")
    g, lab = nodes(c)
    if any(l.startswith(LOCK) for l in lab): return row("locked")
    if X.tpl and (CDL_NODE not in lab or LUT_NODE not in lab) and g.GetNumNodes() == 1:
        if g.ApplyGradeFromDRX(X.tpl, 0): g, lab = nodes(c)  # opt-in, replaces grade
    if CDL_NODE not in lab or LUT_NODE not in lab: return row("skip", "no AM_CDL/AM_LUT nodes")
    idx = {"cdl": lab[CDL_NODE], "lut": lab[LUT_NODE]}
    if idx["cdl"] > idx["lut"]: return row("skip", "AM_CDL must come before AM_LUT")
    if X.rollback:
        set_nodes(c, g, idx, X.neutral); X.state.pop(key, None); return row("reset")
    old = X.state.get(key, {})
    if old.get("sig") == X.sig and not X.force: return row("unchanged")
    prev = old.get("applied", X.neutral)

    set_nodes(c, g, idx, X.neutral)  # measure the clip WITHOUT our own nodes
    new = None
    try:
        pxs = {}
        for f in SAMPLES:
            p = grab(c, f, X)
            if p: pxs[f] = px(p)
        if not pxs: return row("fail", "no frames grabbed")
        P, fn, d0, d1 = solve(np.concatenate(list(pxs.values())), X.ref)
        note = f"dE {d0:.1f} -> {d1:.1f}"
        if d0 > MAX_START_DE: return row("skip", note + " (scene too different)")
        if d1 > d0 * (1 - MIN_GAIN): return row("skip", note + " (no real gain)")
        if X.dry: return row("dry", note)
        lut = WORKDIR / "luts" / f"am_{hashlib.sha1(key.encode()).hexdigest()[:10]}_{int(time.time())}.cube"
        write_cube(lut, fn, LUT_SIZE); X.proj.RefreshLUTList()
        cand = {"cdl": fmt(P), "lut": str(lut)}
        if not set_nodes(c, g, idx, cand): raise RuntimeError("Resolve rejected the grade")
        if X.verify:  # closed loop: re-measure what Resolve actually rendered
            mf = SAMPLES[len(SAMPLES) // 2]
            q = grab(c, mf, X)
            if q and mf in pxs and dist(px(q), X.ref) > dist(pxs[mf], X.ref):
                raise RuntimeError("verify failed: result worse than source")
        new = cand
        X.state[key] = {"sig": X.sig, "applied": cand}
        return row("ok", note)
    except Exception as e:
        return row("fail", repr(e))
    finally:
        if new is None: set_nodes(c, g, idx, prev)  # never leave a clip half-done

# ---------------- MAIN ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=REFERENCE)
    ap.add_argument("--template", default="")
    ap.add_argument("--dry-run", action="store_true", default=DRY_RUN)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    a, _ = ap.parse_known_args()

    res = globals().get("resolve")
    if res is None:
        try:
            import DaVinciResolveScript as dvr
            res = dvr.scriptapp("Resolve")
        except ImportError: pass
    if res is None:
        sys.exit("Cannot reach Resolve. External runs need Studio + Preferences > System > General > External scripting = Local.")
    proj = res.GetProjectManager().GetCurrentProject()
    tl = proj.GetCurrentTimeline() if proj else None
    if not tl: sys.exit("Open a project and a timeline first.")
    if not a.rollback and not Path(a.ref).is_file(): sys.exit("Reference image not found (--ref / REFERENCE).")
    if str(proj.GetSetting("colorScienceMode")) != "davinciYRGB":
        print("WARN: color-managed project. Keep AM nodes AFTER your color-space transform.")

    (WORKDIR / "luts").mkdir(parents=True, exist_ok=True)
    ident = WORKDIR / "identity.cube"; write_cube(ident, lambda x: x, 17)
    ref = None if a.rollback else px(a.ref)
    knobs = repr([STRENGTH_CDL, STRENGTH_AB, STRENGTH_L, SKIN_PROTECT, LUT_SIZE, SAMPLES]).encode()
    sig = "" if ref is None else hashlib.sha1(Path(a.ref).read_bytes() + knobs).hexdigest()[:10]
    gs = lambda k: tl.GetSetting(k) or proj.GetSetting(k)
    fps = int(round(float(str(gs("timelineFrameRate")).split()[0])))
    df = fps == 30 and str(gs("timelineDropFrameTimecode")) == "1"

    page, home = res.GetCurrentPage(), tl.GetCurrentTimecode()
    res.OpenPage("color")
    R = []
    with tempfile.TemporaryDirectory() as t:
        X = NS(proj=proj, tl=tl, fps=fps, df=df, tmp=Path(t), ref=ref, sig=sig, state=load_state(),
               neutral={"cdl": NEUTRAL, "lut": str(ident)}, tpl=a.template, force=a.force,
               dry=a.dry_run, verify=not a.no_verify, rollback=a.rollback)
        try:
            for tr in TRACKS:
                for c in tl.GetItemListInTrack("video", tr) or []:
                    try: R.append(process(c, X))
                    except Exception as e: R.append({"clip": c.GetName(), "status": "fail", "note": repr(e)})
                    save_state(X.state)
        finally:
            tl.SetCurrentTimecode(home); res.OpenPage(page)
            save_state(X.state)
    (WORKDIR / "report.json").write_text(json.dumps(R, indent=1))
    for r in R: print(f"[{r['status']:>9}] {r['clip']}  {r['note']}")

if __name__ == "__main__":
    main()