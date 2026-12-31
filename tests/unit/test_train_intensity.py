"""PI-CAI baseline intensity augmentation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from prostatedx.train import intensity
from prostatedx.train.data import AugmentConfig, train_transform
from prostatedx.train.intensity import RandBaselineIntensityd, contrast, gamma, low_resolution
from prostatedx.train.run import compose_config

SHAPE = (3, 6, 32, 32)


def _image() -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(0).normal(size=SHAPE).astype(np.float32))


def _force(monkeypatch: pytest.MonkeyPatch, value: float) -> None:
    for name in vars(intensity).copy():
        if name.endswith("_PROB"):
            monkeypatch.setattr(intensity, name, value)


def test_changes_only_the_image_and_not_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    _force(monkeypatch, 1.0)
    img, mask = _image(), torch.ones(1, *SHAPE[1:])
    before = img.clone()
    t = RandBaselineIntensityd()
    t.set_random_state(seed=1)
    out = t({"image": img, "gland": mask})
    assert torch.equal(img, before) and out["gland"] is mask
    assert out["image"].dtype == torch.float32 and out["image"].shape == SHAPE
    assert torch.isfinite(out["image"]).all() and not torch.equal(out["image"], before)


def test_nothing_drawn_leaves_the_image_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    _force(monkeypatch, 0.0)
    img = _image()
    assert torch.equal(RandBaselineIntensityd()({"image": img})["image"], img)


def test_seed_makes_it_repeatable() -> None:
    def run(seed: int) -> torch.Tensor:
        t = train_transform(AugmentConfig(baseline_intensity=True))
        assert t is not None
        t.set_random_state(seed=seed)  # type: ignore[attr-defined]
        m = torch.ones(1, *SHAPE[1:])
        items = [t({"image": _image(), "lesion": m, "gland": m})["image"] for _ in range(8)]
        return torch.stack([torch.as_tensor(np.asarray(i)) for i in items])

    assert torch.equal(run(3), run(3)) and not torch.equal(run(3), run(4))


def test_channel_functions() -> None:
    ch = _image()[0].numpy()
    for inverted in (False, True):
        g = gamma(ch, 1.4, inverted)
        assert g.mean() == pytest.approx(ch.mean(), abs=1e-4)
        assert g.std() == pytest.approx(ch.std(), abs=1e-4)
        np.testing.assert_allclose(gamma(ch, 1.0, inverted), ch, atol=1e-4)
    c = contrast(ch, 1.25)
    assert c.min() >= ch.min() and c.max() <= ch.max() and c.std() > ch.std()
    low = low_resolution(ch, 0.5)
    assert low.shape == ch.shape and low.std() < ch.std()
    np.testing.assert_array_equal(low_resolution(ch, 1.0), ch)
    flat = np.zeros((4, 8, 8), np.float32)  # an empty channel must not become NaN
    assert np.isfinite(gamma(flat, 0.7)).all() and np.isfinite(contrast(flat, 1.2)).all()


def test_both_fold0_experiments_use_the_same_recipe() -> None:
    mm, img = (compose_config(e, []) for e in ("mm_fold0", "img_fold0"))
    assert mm.data == img.data and mm.optim == img.optim and mm.trainer == img.trainer
    assert mm.trainer.max_epochs == 40 and mm.data.augment.baseline_intensity


@pytest.mark.parametrize("fold", [1, 2, 3])
@pytest.mark.parametrize("arm", ["mm", "img"])
def test_other_folds_change_only_the_held_out_fold(arm: str, fold: int) -> None:
    """ADR-0015: folds 1-3 use the frozen fold 0 recipe and seed."""
    base, new = (compose_config(f"{arm}_fold{k}", []) for k in (0, fold))
    assert new.data.val_fold == fold
    new.data.val_fold = 0
    assert new == base


def test_detach_experiments_change_only_the_case_gradient_and_one_seed() -> None:
    """ADR-0010 amendment 2: the same change for both models; image-only gets its own seed."""
    for name, seed in (("mm_fold0", 20261217), ("img_fold0", 20261218)):
        base, new = compose_config(name, []), compose_config(f"{name}_detach", [])
        assert not base.model.detach_image_features and new.model.detach_image_features
        assert new.seed == seed
        new.model.detach_image_features = False
        new.seed = base.seed
        assert new == base
