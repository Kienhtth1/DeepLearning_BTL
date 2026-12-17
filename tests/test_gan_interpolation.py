import pytest
import torch

from src.models.cdcgan import ConditionalDCGAN
from src.models.dcgan import DCGAN
from src.utils.interpolation import lerp, slerp


def test_interpolation_vectors():
    a = torch.tensor([1., 0.])
    b = torch.tensor([0., 3.])
    t = torch.linspace(0, 1, 5)
    path = slerp(a, b, t)
    torch.testing.assert_close(path[[0, -1]], torch.stack([a, b]))
    torch.testing.assert_close(path.norm(dim=-1), 1 + 2 * t)
    torch.testing.assert_close(lerp(a, b, 0.5), (a + b) / 2)
    for other in (a, a * 2, a + 1e-6 * b, -a, torch.zeros_like(a)):
        torch.testing.assert_close(slerp(a, other, t), lerp(a, other, t))


def test_dcgan_interpolation():
    model = DCGAN(1, 32, latent_dim=8, ngf=8, ndf=8)
    z1, z2 = torch.randn(2, 3, 8, 1, 1)
    for method in ("lerp", "slerp"):
        images = model.interpolate(z1, z2, steps=5, method=method)
        assert not images.requires_grad and not model.training
        assert images.shape == (15, 1, 32, 32) and images.abs().max() <= 1
        torch.testing.assert_close(images[::5], model.generator(z1))
        torch.testing.assert_close(images[4::5], model.generator(z2))
    with pytest.raises(ValueError):
        model.interpolate(z1, z2, method="unknown")


def test_cdcgan_interpolation():
    model = ConditionalDCGAN(1, 32, latent_dim=8, ngf=8, ndf=8)
    z1, z2 = torch.randn(2, 2, 8)
    y1, y2 = torch.tensor([0, 5]), torch.tensor([2, 7])
    state = {k: v.clone() for k, v in model.state_dict().items()}
    images = model.interpolate_latent(z1, z2, y1, steps=3)
    assert images.shape == (6, 1, 32, 32) and not images.requires_grad
    torch.testing.assert_close(images[::3], model.generator(z1, y1))
    torch.testing.assert_close(images[2::3], model.generator(z2, y1))

    z = z1[0].expand(2, -1)
    images = model.interpolate_class(z1[0], y1, y2, steps=3)
    assert images.shape == (6, 1, 32, 32) and images.abs().max() <= 1
    torch.testing.assert_close(images[::3], model.generator(z, y1))
    torch.testing.assert_close(images[2::3], model.generator(z, y2))
    mid = (model.generator.label_emb(y1) + model.generator.label_emb(y2)) / 2
    torch.testing.assert_close(images[1::3], model.generator.net(torch.cat([z, mid], dim=1)))
    torch.testing.assert_close(model.state_dict(), state)
