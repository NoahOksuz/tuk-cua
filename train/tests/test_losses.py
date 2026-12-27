"""CPU checks of the loss math.  python -m pytest -q tests  (or python tests/test_losses.py)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn.functional as F
from cuatrain import losses as L


def _setup(N=37, H=16, V=50, k=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(N, H, generator=g, requires_grad=True)
    W = torch.randn(V, H, generator=g, requires_grad=True)
    t_logits = torch.randn(N, V, generator=g) * 2
    t_lp = torch.log_softmax(t_logits, -1)
    top = t_lp.topk(k, -1)
    return h, W, t_lp, top


def test_tail_kl_equals_exact_kl_when_k_is_vocab():
    h, W, t_lp, top = _setup(k=50)
    valid = torch.ones_like(top.values)
    got = L._chunked(h, W, lambda lg, i, l, v: L._topk_kl_fn(lg, i, l, v, tail=True),
                     {"i": top.indices, "l": top.values, "v": valid}, chunk=7)
    s_lp = torch.log_softmax(h @ W.T, -1)
    exact = (t_lp.exp() * (t_lp - s_lp)).sum()
    assert torch.allclose(got, exact, rtol=1e-4, atol=1e-4), (got, exact)


def test_tail_kl_is_lower_bound_and_nonneg():
    h, W, t_lp, top = _setup(k=8)
    valid = torch.ones_like(top.values)
    s_lp = torch.log_softmax(h @ W.T, -1)
    exact = (t_lp.exp() * (t_lp - s_lp)).sum(-1)
    tail = torch.stack([L._topk_kl_fn((h @ W.T)[i:i + 1], top.indices[i:i + 1], top.values[i:i + 1], valid[i:i + 1])
                        for i in range(h.shape[0])])
    assert (tail >= -1e-5).all() and (tail <= exact + 1e-4).all()  # data processing inequality on a coarser partition


def test_chunked_grad_matches_unchunked():
    h, W, t_lp, top = _setup(k=8)
    valid = torch.ones_like(top.values)
    fn = lambda lg, i, l, v: L._topk_kl_fn(lg, i, l, v, tail=True)
    a = L._chunked(h, W, fn, {"i": top.indices, "l": top.values, "v": valid}, chunk=5)
    ga = torch.autograd.grad(a, [h, W])
    b = fn((h @ W.T).float(), top.indices, top.values, valid)
    gb = torch.autograd.grad(b, [h, W])
    assert torch.allclose(a, b, atol=1e-4) and all(torch.allclose(x, y, atol=1e-4) for x, y in zip(ga, gb))


def test_ce_chunked():
    h, W, _, _ = _setup()
    tgt = torch.randint(0, 50, (h.shape[0],))
    a = L._chunked(h, W, L._ce_sum, {"target": tgt}, chunk=6)
    b = F.cross_entropy(h @ W.T, tgt, reduction="sum")
    assert torch.allclose(a, b, atol=1e-4)


def test_weighted_ce_chunked():
    h, W, _, _ = _setup()
    tgt = torch.randint(0, 50, (h.shape[0],))
    w = torch.rand(h.shape[0])
    a = L._chunked(h, W, L._wce_sum, {"target": tgt, "weight_": w}, chunk=6)
    b = (F.cross_entropy(h @ W.T, tgt, reduction="none") * w).sum()
    assert torch.allclose(a, b, atol=1e-4)
    ones = L._chunked(h, W, L._wce_sum, {"target": tgt, "weight_": torch.ones_like(w)}, chunk=6)
    assert torch.allclose(ones, L._chunked(h, W, L._ce_sum, {"target": tgt}, chunk=6), atol=1e-5)


def test_weighted_ce_parts():
    h, W, _, _ = _setup()
    tgt = torch.randint(0, 50, (h.shape[0],))
    w = torch.where(torch.rand(h.shape[0]) < 0.5, torch.ones(h.shape[0]), torch.full((h.shape[0],), 0.4))
    act = (w == 1.0).float()
    v = L._chunked(h, W, L._wce_parts, {"target": tgt, "weight_": w, "act_": act}, chunk=6)
    ce = F.cross_entropy(h @ W.T, tgt, reduction="none")
    assert torch.allclose(v, torch.stack([(ce * w).sum(), (ce * act).sum(), (ce * (1 - act)).sum()]), atol=1e-4)
    g1 = torch.autograd.grad(v[0], [h, W])
    g2 = torch.autograd.grad(L._chunked(h, W, L._wce_sum, {"target": tgt, "weight_": w}, chunk=6), [h, W])
    assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(g1, g2))


class _Tok:
    _ids = {"<tool_call>": 3, "</tool_call>": 4, "<|im_end|>": 2}

    def convert_tokens_to_ids(self, t):
        return self._ids[t]


def test_token_weights_action_vs_reasoning():
    from cuatrain.encode import Encoder
    enc = Encoder.__new__(Encoder)
    enc.tok, enc.im_end = _Tok(), 2
    #       0  1  2(end) | span 3..: think(7) text(8) \n(9) <tool_call>(3) x(10) </tool_call>(4) \n(9) <|im_end|>(2)
    ids = [1, 5, 2, 7, 8, 9, 3, 10, 4, 9, 2]
    w = enc.token_weights(ids, [(3, 11)], 0.4).tolist()
    assert w[:3] == [0, 0, 0]
    assert [round(x, 2) for x in w[3:]] == [0.4, 0.4, 0.4, 1.0, 1.0, 1.0, 0.4, 1.0], w


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
