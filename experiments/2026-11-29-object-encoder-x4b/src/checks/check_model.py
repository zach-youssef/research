"""check_model: the chunked, checkpointed decoder equals the naive one (values and gradients,
float64); torch.autograd.gradcheck on the alpha-weighted motion reconstruction; a forward and
backward of the full model at smoke size; Stage P's switches: recompute on/off and decoder chunk
sizes give the same loss and gradients in float64, every combination of the rung and Stage P
model flags runs forward and backward, CPU bf16 autocast stays within 5e-2 of fp32; the sampled
init's mean and std over 10k draws are within 5% of mu and sigma."""

import itertools

import torch

from model import Decoder, SlotVideoModel, loss_terms, losses
import train as TR


def check_decoder_equiv():
    torch.manual_seed(0)
    dec = Decoder(dim=8, n_pos=30, feat_dim=5, hidden=6, chunk=3).double()
    slots = torch.randn(2, 7, 8, dtype=torch.float64, requires_grad=True)
    for wf in (False, True):
        a1, r1, v1 = dec(slots, with_feat=wf, use_checkpoint=True)
        a2, r2, v2 = dec.decode_naive(slots, with_feat=wf)
        assert torch.allclose(a1, a2, atol=1e-10) and torch.allclose(r1, r2, atol=1e-10)
        g1 = torch.autograd.grad((r1 ** 2).sum() + (a1 * torch.arange(30.0, dtype=torch.float64)).sum(), [slots] + list(dec.parameters()), allow_unused=True)
        g2 = torch.autograd.grad((r2 ** 2).sum() + (a2 * torch.arange(30.0, dtype=torch.float64)).sum(), [slots] + list(dec.parameters()), allow_unused=True)
        for x, y in zip(g1, g2):
            if x is None or y is None:
                assert x is None and y is None
                continue
            assert torch.allclose(x, y, atol=1e-9), (x - y).abs().max()


def check_motion_gradcheck():
    torch.manual_seed(1)
    alpha_logits = torch.randn(1, 4, 6, dtype=torch.float64, requires_grad=True)
    vel = torch.randn(1, 4, 2, dtype=torch.float64, requires_grad=True)

    def recon(al, v):
        return torch.einsum("bkp,bkc->bpc", al.softmax(1), v)

    assert torch.autograd.gradcheck(recon, (alpha_logits, vel))


def check_full_model():
    torch.manual_seed(2)
    m = SlotVideoModel(n_slots=5, grid=(4, 6), feat_dim=3, dim=16, dec_hidden=8, dec_chunk=2)
    rgb = torch.rand(2, 3, 3, 16, 24)
    diff = torch.rand(2, 3, 3, 16, 24) - 0.5
    out = m(rgb, diff)
    assert len(out) == 3 and out[0]["alpha"].shape == (2, 5, 24)
    assert torch.allclose(out[-1]["alpha"].sum(1), torch.ones(2, 24), atol=1e-5)
    loss, _ = losses(out, torch.rand(2, 3, 24, 3), torch.rand(2, 24, 3), torch.rand(2, 2, 24, 2))
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())


def tiny(pos="table", init="learned", feat_in=False, chunk=2, k=5, sa_detach=False):
    torch.manual_seed(3)
    m = SlotVideoModel(n_slots=k, grid=(4, 6), feat_dim=3, dim=16, dec_hidden=8, dec_chunk=chunk, pos=pos, init=init, feat_in=feat_in)
    m.sa.detach = sa_detach
    return m


def batch(dtype=torch.float32, b=2):
    g = torch.Generator().manual_seed(4)
    r = lambda *s: torch.rand(*s, generator=g, dtype=dtype)
    return {"rgb": r(b, 3, 3, 16, 24), "diff": r(b, 3, 3, 16, 24) - 0.5, "feats": r(b, 3, 24, 3), "rgb_t": r(b, 3, 24, 3), "feat_t": r(b, 24, 3), "disp_t": r(b, 2, 24, 2)}


def loss_of(m, x, use_checkpoint, noise=None):
    out = m(x["rgb"], x["diff"], use_checkpoint=use_checkpoint, feats_in=x["feats"] if m.feat_in else None, init_noise=noise)
    return losses(out, x["rgb_t"], x["feat_t"], x["disp_t"])[0]


def check_switch_equiv():
    for pos in ("table", "fourier"):
        ref = tiny(pos=pos, chunk=5).double()
        x = batch(torch.float64)
        l0 = loss_of(ref, x, False)
        g0 = torch.autograd.grad(l0, list(ref.parameters()), allow_unused=True)
        for chunk, ck in ((5, True), (2, True), (2, False), (1, True), (4, False)):
            m = tiny(pos=pos, chunk=chunk).double()
            m.load_state_dict(ref.state_dict())
            l1 = loss_of(m, x, ck)
            g1 = torch.autograd.grad(l1, list(m.parameters()), allow_unused=True)
            assert abs(float((l1 - l0).detach())) < 1e-10, (pos, chunk, ck)
            for a, b in zip(g0, g1):
                assert (a is None) == (b is None)
                if a is not None:
                    assert torch.allclose(a, b, atol=1e-9), (pos, chunk, ck, (a - b).abs().max())


def check_flag_combinations():
    x = batch()
    for pos, init, feat_in, det, ck in itertools.product(("table", "fourier"), ("learned", "sampled"), (False, True), (False, True), (False, True)):
        m = tiny(pos=pos, init=init, feat_in=feat_in, sa_detach=det)
        loss = loss_of(m, x, ck)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for n, p in m.named_parameters() if p.requires_grad), (pos, init, feat_in, det)


def check_bf16():
    x = batch()
    m = tiny()
    l32 = float(loss_of(m, x, True).detach())
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = m(x["rgb"], x["diff"], use_checkpoint=True)
    l16 = float(losses(out, x["rgb_t"], x["feat_t"], x["disp_t"])[0].detach())
    assert abs(l16 - l32) / l32 < 5e-2, (l16, l32)


def check_sampled_init():
    m = tiny(init="sampled")
    with torch.no_grad():
        m.logsig.copy_(torch.linspace(-1, 0.5, 16))
        s = m.init_slots(10000 // 5 + 1)
    s = s.reshape(-1, 16)
    sig = m.logsig.exp()
    assert ((s.mean(0) - m.mu).abs() <= 0.05 * sig).all(), (s.mean(0) - m.mu)
    assert ((s.std(0) / sig - 1).abs() <= 0.05).all(), s.std(0) / sig


def balance_reference(m, x):
    """The pre-fix balance_motion: one no-recompute pass, retain_graph between the two grads."""
    params = list(m.sa.parameters())
    out = m(x["rgb"], x["diff"], use_checkpoint=False, feats_in=x["feats_in"])
    l_feat, l_mot, _ = loss_terms(out, x["rgb_t"], x["feat_t"], x["disp_t"])
    gf = torch.autograd.grad(l_feat, params, retain_graph=True)
    gm = torch.autograd.grad(l_mot, params)
    nf = float(torch.sqrt(sum(g.pow(2).sum() for g in gf)))
    nm = float(torch.sqrt(sum(g.pow(2).sum() for g in gm)))
    return nf / nm, nf, nm


def check_balance_motion():
    """The micro-batched, two-pass, recomputed motion balance (the R1 VRAM fix) gives the weight
    the single full-batch retain_graph pass gave, for each init and input kind and 1, 2 or 4
    parts, and draws a sampled init's noise once for the whole batch (every pass sees the same
    slots; the RNG ends where one pass leaves it)."""
    assert [TR.balance_parts(b) for b in (16, 8, 6, 5, 2, 1)] == [4, 4, 3, 1, 2, 1]
    for init, feat_in, ck, parts in itertools.product(("learned", "sampled"), (False, True), (True, False), (1, 2, 4)):
        m = tiny(init=init, feat_in=feat_in, chunk=2).double()
        b = batch(torch.float64, b=8)
        x = dict(b, feats_in=b["feats"] if feat_in else None)
        torch.manual_seed(11)
        ref = balance_reference(m, x)
        after_ref = torch.rand(3)
        torch.manual_seed(11)
        got = TR.balance_motion(m, x, use_checkpoint=ck, parts=parts)
        after_got = torch.rand(3)
        for a, g in zip(ref, got):
            assert abs(a - g) <= 1e-9 * max(1.0, abs(a)), (init, feat_in, ck, parts, ref, got)
        assert torch.equal(after_ref, after_got), (init, feat_in, ck, parts)
        assert all(p.grad is None for p in m.parameters()), "balance_motion must not leave .grad"


def run():
    check_switch_equiv()
    check_flag_combinations()
    check_bf16()
    check_sampled_init()
    check_balance_motion()
    check_decoder_equiv()
    check_motion_gradcheck()
    check_full_model()
    return "ok"
