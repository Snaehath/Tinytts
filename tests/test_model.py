import numpy as np
import torch

from chirrup.audio import MelExtractor
from chirrup.config import ModelConfig
from chirrup.data import FrameBucketSampler, collate
from chirrup.model import Chirrup
from chirrup.model.alignment import gaussian_log_likelihood, monotonic_alignment_search
from chirrup.model.duration import length_regulate
from chirrup.quantize import quantize_state, restore_state

SMALL = ModelConfig(vocab_size=83, enc_dim=64, enc_layers=2, enc_heads=2, enc_ffn_dim=128, dur_channels=64,
                    flow_dim=64, flow_layers=4, flow_time_dim=32)


def _reference_mas(S):
    """Straightforward O(T_text * T_mel) DP with explicit backpointers."""
    tx, ty = S.shape
    Q = np.full((tx, ty), -np.inf)
    Q[0, 0] = S[0, 0]
    for j in range(1, ty):
        for i in range(min(j + 1, tx)):
            prev = Q[i, j - 1] if i <= j - 1 else -np.inf
            if i > 0:
                prev = max(prev, Q[i - 1, j - 1])
            Q[i, j] = prev + S[i, j]
    return Q[tx - 1, ty - 1]


def test_mas_is_optimal_and_monotonic():
    torch.manual_seed(0)
    S = torch.randn(2, 6, 15)
    A = monotonic_alignment_search(S, torch.tensor([6, 4]), torch.tensor([15, 9]))
    for b, (tx, ty) in enumerate([(6, 15), (4, 9)]):
        a = A[b, :tx, :ty]
        assert torch.all(a.sum(0) == 1)  # each frame -> exactly one token
        assert torch.all(a.sum(1) >= 1)  # each token gets >= 1 frame
        idx = a.argmax(0)
        assert torch.all(idx[1:] - idx[:-1] >= 0) and idx[0] == 0 and idx[-1] == tx - 1
        assert np.isclose((S[b, :tx, :ty] * a).sum().item(), _reference_mas(S[b, :tx, :ty].numpy()), atol=1e-4)
        assert A[b, tx:].sum() == 0 and A[b, :, ty:].sum() == 0


def test_log_likelihood_matches_direct():
    mu, mel = torch.randn(2, 80, 5), torch.randn(2, 80, 7)
    direct = -0.5 * ((mel[:, :, None, :] - mu[:, :, :, None]) ** 2).sum(1) - 0.5 * 80 * np.log(2 * np.pi)
    assert torch.allclose(gaussian_log_likelihood(mu, mel), direct, atol=1e-3)


def test_length_regulate():
    h = torch.arange(3.0).view(1, 1, 3)
    out = length_regulate(h, torch.tensor([[2, 0, 3]]))
    assert out.tolist() == [[[0, 0, 2, 2, 2]]]


def test_mel_frames_match_vocoder_hop():
    wav = torch.randn(22050)
    mel = MelExtractor()(wav)
    assert mel.shape == (1, 80, 22050 // 256)


def test_forward_backward_and_synthesize():
    torch.manual_seed(0)
    model = Chirrup(SMALL)
    batch = collate([(torch.randint(5, 83, (11,)), torch.randn(80, 40) - 5, "a"),
                     (torch.randint(5, 83, (7,)), torch.randn(80, 25) - 5, "b")])
    losses = model(batch["tokens"], batch["token_lengths"], batch["mel"], batch["mel_lengths"])
    assert torch.isfinite(losses.total)
    losses.total.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    mel, lengths = model.synthesize(torch.randint(5, 83, (9,)), steps=3)
    assert mel.shape[:2] == (1, 80) and mel.shape[-1] == lengths[0] and torch.isfinite(mel).all()


def test_padding_does_not_change_output():
    """Normalisation is per-frame, so a padded batch must give the same velocity as alone."""
    torch.manual_seed(0)
    model = Chirrup(SMALL).eval()
    net = model.flow.net
    torch.nn.init.normal_(net.out_proj.weight, std=0.02)
    x, mu, cond = torch.randn(1, 80, 20), torch.randn(1, 80, 20), torch.randn(1, 64, 20)
    t = torch.tensor([0.3])
    alone = net(x, t, mu, cond, torch.ones(1, 1, 20))
    pad = lambda z: torch.cat([z, torch.randn(1, z.size(1), 15) * 10], -1)  # noqa: E731
    mask = torch.cat([torch.ones(1, 1, 20), torch.zeros(1, 1, 15)], -1)
    padded = net(pad(x), t, pad(mu), pad(cond), mask)[..., :20]
    assert torch.allclose(alone, padded, atol=1e-5)


def test_bucket_sampler_respects_budget():
    lengths = [int(x) for x in np.random.RandomState(0).randint(50, 800, 500)]
    s = FrameBucketSampler(lengths, max_frames=3000)
    batches = list(s)
    assert sorted(i for b in batches for i in b) == list(range(500))
    assert all(max(lengths[i] for i in b) * len(b) <= 3000 for b in batches)


def test_int8_roundtrip():
    state = Chirrup(SMALL).state_dict()
    packed = quantize_state(state)
    restored = restore_state(packed)
    Chirrup(SMALL).load_state_dict(restored)
    for name, w in state.items():
        if isinstance(packed[name], dict):
            assert packed[name]["int8"].dtype == torch.int8
            assert torch.all((restored[name] - w).abs() <= packed[name]["scale"] * 0.501)
        else:
            assert torch.equal(restored[name], w)
