"""check_model: the chunked, checkpointed decoder equals the naive one (values and gradients,
float64); torch.autograd.gradcheck on the alpha-weighted motion reconstruction; a forward and
backward of the full model at smoke size."""

import torch

from model import Decoder, SlotVideoModel, losses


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


def run():
    check_decoder_equiv()
    check_motion_gradcheck()
    check_full_model()
    return "ok"
