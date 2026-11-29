"""Independent reference implementations (plan.md, "Stage B"), written from the papers, not from
X4a's model.py: Slot Attention from Locatello et al. 2020, Algorithm 1 (LayerNorm on inputs,
dot-product attention normalised over slots, eps, weighted mean over inputs, GRU, residual MLP),
and a DINOSAUR-style MLP broadcast decoder (each slot decoded at every position; alpha is the
softmax over slots of a per-slot logit; the reconstruction is the alpha-weighted sum).

Parameters are plain tensors in a dict (`P`), so matched weights can be copied in from X4a's
modules by `params_from_x4a` and compared with X4a's outputs. Every op is spelled out (LayerNorm,
GRU gates, softmax) rather than calling the nn modules under test.
"""

import math

import torch


def layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * w + b


def linear(x, w, b=None):
    y = x @ w.t()
    return y if b is None else y + b


def softmax(x, dim):
    e = torch.exp(x - x.max(dim, keepdim=True).values)
    return e / e.sum(dim, keepdim=True)


def gru(x, h, w_ih, w_hh, b_ih, b_hh):
    """GRU cell (Cho et al. 2014, the cuDNN/PyTorch variant: r gates the hidden projection)."""
    d = h.shape[-1]
    gi = linear(x, w_ih, b_ih)
    gh = linear(h, w_hh, b_hh)
    r = torch.sigmoid(gi[..., :d] + gh[..., :d])
    z = torch.sigmoid(gi[..., d : 2 * d] + gh[..., d : 2 * d])
    n = torch.tanh(gi[..., 2 * d :] + r * gh[..., 2 * d :])
    return (1 - z) * n + z * h


def slot_attention(inputs, slots, P, iters=3, eps=1e-8):
    """Algorithm 1. inputs [B, N, D], slots [B, K, D]. Returns slots and the last iteration's
    attention [B, K, N] (softmax over slots, before eps and renormalisation)."""
    d = inputs.shape[-1]
    x = layer_norm(inputs, P["ln_in.w"], P["ln_in.b"])
    k = linear(x, P["k"])
    v = linear(x, P["v"])
    attn = None
    for _ in range(iters):
        prev = slots
        q = linear(layer_norm(slots, P["ln_s.w"], P["ln_s.b"]), P["q"])
        dots = torch.einsum("bkd,bnd->bkn", q, k) / math.sqrt(d)
        attn = softmax(dots, 1)
        a = attn + eps
        a = a / a.sum(-1, keepdim=True)
        updates = torch.einsum("bkn,bnd->bkd", a, v)
        slots = gru(updates, prev, P["gru.w_ih"], P["gru.w_hh"], P["gru.b_ih"], P["gru.b_hh"])
        hmid = torch.relu(linear(layer_norm(slots, P["ln_m.w"], P["ln_m.b"]), P["mlp1.w"], P["mlp1.b"]))
        slots = slots + linear(hmid, P["mlp2.w"], P["mlp2.b"])
    return slots, attn


def decode(slots, P, n_out):
    """MLP broadcast decoder. slots [B, K, D]; returns alpha [B, K, P], recon [B, P, n_out],
    vel [B, K, 2]. Layer 1 is Ws s + b + pos[p] (the slot and a learned position embedding)."""
    b, kk, _ = slots.shape
    logits = []
    vals = []
    for j in range(kk):  # one slot at a time, broadcast over positions
        h = torch.relu(linear(slots[:, j], P["dec.ws.w"], P["dec.ws.b"])[:, None, :] + P["dec.pos"][None])
        h = torch.relu(linear(h, P["dec.w2.w"], P["dec.w2.b"]))
        o = linear(h, P["dec.w3.w"][: 1 + n_out], P["dec.w3.b"][: 1 + n_out])
        logits.append(o[..., 0])
        vals.append(o[..., 1:])
    alpha = softmax(torch.stack(logits, 1), 1)
    recon = (alpha[..., None] * torch.stack(vals, 1)).sum(1)
    return alpha, recon, linear(slots, P["dec.vel.w"], P["dec.vel.b"])


def locatello_init(dim, gen):
    """Shared Gaussian slot init (mu, log sigma), Glorot-uniform on shape [1, 1, D] as in the
    authors' code: bound sqrt(6 / (fan_in + fan_out)) = sqrt(6 / (1 + D))."""
    bound = math.sqrt(6.0 / (1 + dim))
    mu = (torch.rand(dim, generator=gen) * 2 - 1) * bound
    logsig = (torch.rand(dim, generator=gen) * 2 - 1) * bound
    return mu, logsig


def sample_slots(mu, logsig, b, k, gen):
    return mu + torch.exp(logsig) * torch.randn(b, k, mu.shape[0], generator=gen, dtype=mu.dtype)


SA_MAP = {
    "ln_in.w": "norm_in.weight", "ln_in.b": "norm_in.bias",
    "ln_s.w": "norm_slots.weight", "ln_s.b": "norm_slots.bias",
    "ln_m.w": "norm_mlp.weight", "ln_m.b": "norm_mlp.bias",
    "q": "q.weight", "k": "k.weight", "v": "v.weight",
    "gru.w_ih": "gru.weight_ih", "gru.w_hh": "gru.weight_hh", "gru.b_ih": "gru.bias_ih", "gru.b_hh": "gru.bias_hh",
    "mlp1.w": "mlp.0.weight", "mlp1.b": "mlp.0.bias", "mlp2.w": "mlp.2.weight", "mlp2.b": "mlp.2.bias",
}
DEC_MAP = {
    "dec.ws.w": "ws.weight", "dec.ws.b": "ws.bias", "dec.pos": "pos",
    "dec.w2.w": "w2.weight", "dec.w2.b": "w2.bias", "dec.w3.w": "w3.weight", "dec.w3.b": "w3.bias",
    "dec.vel.w": "vel.weight", "dec.vel.b": "vel.bias",
}


def params_from_x4a(sa=None, dec=None):
    """The same tensors (shared storage, so gradients land on X4a's parameters too) under the
    reference's names."""
    P = {}
    if sa is not None:
        sd = dict(sa.named_parameters())
        P.update({r: sd[x] for r, x in SA_MAP.items()})
    if dec is not None:
        sd = dict(dec.named_parameters())
        P.update({r: sd[x] for r, x in DEC_MAP.items()})
    return P
