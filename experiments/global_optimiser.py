"""
Experiment, not used by make.py: choose all lines at once by gradient descent, then keep the strongest N.
See "Painterly portraits" in HANDOVER.md for what it did well (monochrome) and badly (colour). Kept for reference.
"""
"""
Global optimiser prototype. Every possible chord between nails gets a weight per thread colour; a differentiable
model predicts what the finished piece looks like from a distance; gradient descent finds the weights; then the
weights are pushed to 0/1 (thread or no thread) under a line budget.

Model: per pixel, d_k = total thread coverage of colour k. Fraction of the pixel hidden by thread = 1 - exp(-sum d)
(threads overlap at random). Which colour is on top is taken in proportion to d_k (colours go on in many interleaved
passes). Colours mix in linear light; the loss compares in Oklab after blurring, at two scales.
"""
import sys, json, math, time, os
import numpy as np, torch as t, torch.nn.functional as F
from PIL import Image

def nails(n, W, H):
    """n nails evenly round a W x H rectangle (clockwise from top-left). Returns xy [n,2] in 0..W, 0..H and side ids."""
    per = 2 * (W + H); s = (np.arange(n) + 0.5) * per / n; xy = np.zeros((n, 2)); side = np.zeros(n, int)
    for i, d in enumerate(s):
        if d < W: xy[i] = (d, 0); side[i] = 0
        elif d < W + H: xy[i] = (W, d - W); side[i] = 1
        elif d < 2 * W + H: xy[i] = (W - (d - W - H), H); side[i] = 2
        else: xy[i] = (0, H - (d - 2 * W - H)); side[i] = 3
    return xy, side

def nails_circle(n, W, H):
    a = (np.arange(n) + 0.5) * 2 * np.pi / n
    return np.stack([W / 2 + (W / 2) * np.cos(a), H / 2 - (H / 2) * np.sin(a)], 1), None

def build(n, x, y, thread, shape='rect', min_sep=0.03):
    """Sparse coverage matrix A [pixels, chords]: how much of each pixel one thread on that chord covers."""
    xy, side = (nails if shape == 'rect' else nails_circle)(n, x, y)
    I, J = np.triu_indices(n, 1)
    if side is not None: keep = side[I] != side[J]
    else:
        sep = np.minimum(J - I, n - (J - I)) / n; keep = sep >= min_sep
    I, J = I[keep], J[keep]
    L = np.hypot(*(xy[I] - xy[J]).T); m = int(np.ceil(L.max())) + 1
    rows, cols, vals = [], [], []
    B = 20000
    for s in range(0, len(I), B):
        i, j, l = I[s:s + B], J[s:s + B], L[s:s + B]
        k = np.arange(m)[None, :] + 0.5; valid = k < l[:, None]
        tt = k / l[:, None]
        px = xy[i][:, None, 0] + (xy[j] - xy[i])[:, None, 0] * tt; py = xy[i][:, None, 1] + (xy[j] - xy[i])[:, None, 1] * tt
        ix = np.clip(px.astype(int), 0, x - 1); iy = np.clip(py.astype(int), 0, y - 1)
        c = np.broadcast_to(np.arange(s, s + len(i))[:, None], ix.shape)
        rows.append((iy * x + ix)[valid]); cols.append(c[valid])
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    A = t.sparse_coo_tensor(np.stack([rows, cols]), t.full((len(rows),), float(thread * x)), (x * y, len(I))).coalesce().to_sparse_csr()
    return dict(A=A, I=I, J=J, xy=xy, x=x, y=y, n=n, thread=thread, shape=shape)

def srgb2lin(c): return t.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def lin2srgb(c): c = c.clamp(0, 1); return t.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
M1 = t.tensor([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = t.tensor([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
FLOOR = 0.02  # lifts black a little before the cube root, so tiny differences near black don't dominate
def oklab(lin): return (((lin.clamp(min=0) + FLOOR) @ M1.T) ** (1 / 3)) @ M2.T

def gauss(img, sigma):
    if sigma <= 0: return img
    r = int(3 * sigma) + 1; k = t.exp(-t.arange(-r, r + 1).float() ** 2 / (2 * sigma ** 2)); k /= k.sum()
    z = img.permute(2, 0, 1)[:, None]
    z = F.conv2d(F.pad(z, (r, r, 0, 0), mode='replicate'), k[None, None, None, :]); z = F.conv2d(F.pad(z, (0, 0, r, r), mode='replicate'), k[None, None, :, None])
    return z[:, 0].permute(1, 2, 0)

def predict(D, pal_lin, bg_lin, order_bias=None):
    tot = D.sum(-1, keepdim=True); cov = 1 - t.exp(-tot)
    share = D / tot.clamp(min=1e-6)
    return bg_lin * (1 - cov) + cov * (share @ pal_lin)

def optimise(geo, target_srgb, palette, n_lines, bg=(0, 0, 0), wmap=None, iters=500, lr=0.02, sigmas=(0.8, 3.0), lum=2.0, seed=0, log=print, chroma=1.0, init=0.01, lam_rate=0.002, beta_max=0.02):
    t.manual_seed(seed)
    A, x, y = geo['A'], geo['x'], geo['y']; K = len(palette); nC = A.shape[1]
    pal = srgb2lin(t.tensor(palette, dtype=t.float32) / 255); bgl = srgb2lin(t.tensor(bg, dtype=t.float32) / 255)
    T = oklab(srgb2lin(t.tensor(target_srgb, dtype=t.float32)))
    Tb = [gauss(T, s) for s in sigmas]
    Wm = t.ones(y, x, 1) if wmap is None else t.tensor(wmap, dtype=t.float32)[..., None]
    scale = t.tensor([lum, chroma, chroma])
    th = (t.rand(nC, K) * 2 * init).requires_grad_()   # weights themselves, kept in [0, 1] by clamping after each step
    opt = t.optim.Adam([th], lr=lr); lam = 0.0; t0 = time.time()
    for it in range(iters):
        frac = it / iters
        w = th
        D = t.sparse.mm(A, w).reshape(y, x, K)
        P = oklab(predict(D + 1e-5, pal, bgl))
        fit = sum((((gauss(P, s) - tb) * scale) ** 2 * Wm).mean() for s, tb in zip(sigmas, Tb))
        nl = w.sum()
        binar = (w * (1 - w)).sum() / n_lines
        beta = 0.0 if frac < 0.4 else beta_max * (frac - 0.4) / 0.6
        loss = fit + lam * nl / n_lines + beta * binar
        opt.zero_grad(); loss.backward(); opt.step()
        with t.no_grad(): th.clamp_(0, 1)
        lam = max(0.0, lam + lam_rate * (float(nl.detach()) - n_lines) / n_lines)   # only bites once over the line budget
        if log and (it % 50 == 0 or it == iters - 1): log(f'it {it} fit {float(fit):.5f} lines~{float(nl):.0f} >0.5: {int((w>0.5).sum())} lam {lam:.4f} t {time.time()-t0:.0f}s')
    w = th.detach()
    # exactly n_lines: take the strongest
    flat = w.flatten(); idx = flat.topk(min(n_lines, int((flat > 0.3).sum()))).indices
    sel = t.zeros_like(flat, dtype=t.bool); sel[idx] = True; sel = sel.reshape(nC, K)
    D = t.sparse.mm(A, sel.float()).reshape(y, x, K); P = oklab(predict(D, pal, bgl))
    fit = float(sum((((gauss(P, s) - tb) * scale) ** 2 * Wm).mean() for s, tb in zip(sigmas, Tb)))
    lines = {k: [(int(geo['I'][c]), int(geo['J'][c])) for c in t.nonzero(sel[:, k]).flatten().tolist()] for k in range(K)}
    return lines, dict(fit=fit, pred=lin2srgb(predict(D, pal, bgl)).numpy(), w=w)

def path(lines, n, cycles, order, seed=0):
    """Physical order: cycles x colours; within a group, each next line starts at the nearest free nail. Returns
    [(colour, from, to)] and the total nail-to-nail travel along the edge (in nails)."""
    rng = np.random.default_rng(seed); out = []; travel = 0
    groups = {k: np.array_split(rng.permutation(len(v)), cycles) for k, v in lines.items()}
    for c in range(cycles):
        for k in order:
            L = [lines[k][i] for i in groups[k][c]]
            if not L: continue
            ends = {}
            for q, (a, b) in enumerate(L): ends.setdefault(a, []).append(q); ends.setdefault(b, []).append(q)
            done = np.zeros(len(L), bool); cur = L[0][0]; nails_with = sorted(ends)
            for _ in range(len(L)):
                best = None
                for step in range(n):
                    for cand in ((cur + step) % n, (cur - step) % n):
                        qs = [q for q in ends.get(cand, []) if not done[q]]
                        if qs: best = (cand, qs[0], step); break
                    if best: break
                a, q, step = best; travel += step; done[q] = True
                b = L[q][1] if L[q][0] == a else L[q][0]
                out.append((k, a, b)); cur = b
    return out, travel

def render(seq, geo, palette, out_path, bg=(0, 0, 0), x_out=1400, width=None):
    import cairo
    sx = x_out / geo['x']; y_out = int(round(geo['y'] * sx))
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, x_out, y_out); ctx = cairo.Context(surf)
    ctx.set_source_rgb(*[c / 255 for c in bg]); ctx.paint(); ctx.set_line_width((width or geo['thread']) * x_out)
    P = geo['xy'] * sx; last = None
    for k, i, j in seq:
        if k != last:
            if last is not None: ctx.stroke()
            ctx.set_source_rgb(*[c / 255 for c in palette[k]]); last = k
        ctx.move_to(*P[i]); ctx.line_to(*P[j])
    ctx.stroke(); surf.write_to_png(str(out_path))

def pursue(geo, target_srgb, palette, n_lines, bg=(0, 0, 0), wmap=None, sigmas=(0.8, 3.0), lum=2.0, chroma=1.0, batch=0.02, refine=40, pool=4, seed=0, log=print, per_nail=3, max_rounds=600):
    """
    Discrete version: repeatedly ask "which unused (chord, colour) would improve the picture most if added?" (one
    gradient through the picture model answers this for all of them at once), add a batch of the best, and now and
    then take out the lines that have become harmful. Ends with swap rounds at the full line count.
    """
    g = t.Generator().manual_seed(seed)
    A, x, y = geo['A'], geo['x'], geo['y']; K = len(palette); nC = A.shape[1]; At = A.t().to_sparse_csr()
    pal = srgb2lin(t.tensor(palette, dtype=t.float32) / 255); bgl = srgb2lin(t.tensor(bg, dtype=t.float32) / 255)
    T = oklab(srgb2lin(t.tensor(target_srgb, dtype=t.float32))); Tb = [gauss(T, s) for s in sigmas]
    Wm = t.ones(y, x, 1) if wmap is None else t.tensor(wmap, dtype=t.float32)[..., None]
    scale = t.tensor([lum, chroma, chroma])
    W = t.zeros(nC, K); t0 = time.time(); I, J = t.tensor(geo['I']), t.tensor(geo['J'])
    def grad():
        D = (t.sparse.mm(A, W).reshape(y, x, K) + 1e-4).requires_grad_()
        P = oklab(predict(D, pal, bgl))
        loss = sum((((gauss(P, s) - tb) * scale) ** 2 * Wm).mean() for s, tb in zip(sigmas, Tb))
        (G,) = t.autograd.grad(loss, D)
        return float(loss), t.sparse.mm(At, G.reshape(-1, K))
    def pick(score, m, mask):
        """m lowest scores among mask, sampled from a pool, at most per_nail per nail per colour."""
        s = score.masked_fill(~mask, float('inf')).flatten(); k = min(pool * m, int(mask.sum()))
        if k == 0: return t.empty(0, dtype=t.long)
        cand = s.topk(k, largest=False).indices; cand = cand[s[cand] < 0]
        cand = cand[t.randperm(len(cand), generator=g)]
        cnt = {}; out = []
        for c in cand.tolist():
            ch, kk = divmod(c, K); a, b = int(I[ch]), int(J[ch])
            if cnt.get((a, kk), 0) >= per_nail or cnt.get((b, kk), 0) >= per_nail: continue
            cnt[(a, kk)] = cnt.get((a, kk), 0) + 1; cnt[(b, kk)] = cnt.get((b, kk), 0) + 1; out.append(c)
            if len(out) >= m: break
        return t.tensor(out, dtype=t.long)
    def value(Wt):
        D = t.sparse.mm(A, Wt).reshape(y, x, K) + 1e-4
        P = oklab(predict(D, pal, bgl))
        return float(sum((((gauss(P, s) - tb) * scale) ** 2 * Wm).mean() for s, tb in zip(sigmas, Tb)))
    m = max(1, int(batch * n_lines)); it = 0; stall = 0
    loss, S = grad()
    while stall < 6 and it < max_rounds:
        it += 1; n = int(W.sum()); moved = False
        # try adding a batch; keep it only if the picture really improves, else try half of it
        if n < n_lines:
            add = pick(S, min(m, n_lines - n), W == 0)
            while len(add) > 0:
                W2 = W.clone(); W2.view(-1)[add] = 1; l2 = value(W2)
                if l2 < loss: W, loss, moved = W2, l2, True; break
                add = add[: len(add) // 2]
        # try removing lines that have become harmful
        if it % 2 == 0 or not moved:
            _, S = grad()
            rem = pick(-S, max(1, m // 2), W > 0)
            while len(rem) > 0:
                W2 = W.clone(); W2.view(-1)[rem] = 0; l2 = value(W2)
                if l2 < loss: W, loss, moved = W2, l2, True; break
                rem = rem[: len(rem) // 2]
        stall = 0 if moved else stall + 1
        if moved: _, S = grad()
        if log and it % 20 == 0: log(f'round {it} lines {int(W.sum())} loss {loss:.5f} t {time.time()-t0:.0f}s')
    D = t.sparse.mm(A, W).reshape(y, x, K)
    lines = {k: [(int(geo['I'][c]), int(geo['J'][c])) for c in t.nonzero(W[:, k]).flatten().tolist()] for k in range(K)}
    return lines, dict(fit=loss, pred=lin2srgb(predict(D + 1e-4, pal, bgl)).numpy())
