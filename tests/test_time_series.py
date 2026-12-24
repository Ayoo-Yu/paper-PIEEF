"""CPU regression checks for the direct wind-power interface."""

from pathlib import Path
import sys
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pieef.baselines import (
    DLinearModel,
    ITransformerModel,
    TimesNetModel,
    TimeMixerModel,
)


class DirectForecastTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.history = torch.randn(3, 4, 96, 14)
        self.future = torch.randn(3, 12)

    @torch.no_grad()
    def test_baseline_interface(self):
        x, w = self.history, self.future
        for cls in (DLinearModel, ITransformerModel, TimesNetModel, TimeMixerModel):
            with self.subTest(model=cls.__name__):
                model = cls(seq_len=96, nwp_dim=12).eval()
                y = model.predict_window(x, w)
                self.assertEqual(y.shape, (3, 4))
                common = model(
                    x[..., :1],
                    x_w=x[..., 1:2],
                    x_n_hist=x[..., 2:],
                    x_nwp_target=w[:, None].expand(-1, 4, -1),
                )
                torch.testing.assert_close(common, y, atol=2e-6, rtol=2e-6)
                changed = w.clone()
                changed[0] += 2
                expected = model.target_proj(changed) - model.target_proj(w)
                torch.testing.assert_close(
                    model.predict_window(x, changed) - y,
                    expected.expand_as(y),
                    atol=2e-6,
                    rtol=2e-6,
                )

    @torch.no_grad()
    def test_timesnet_independent_origins(self):
        model = TimesNetModel().eval()
        x, w = self.history, self.future
        single = torch.cat(
            [model.predict_window(x[i : i + 1], w[i : i + 1]) for i in range(len(x))]
        )
        simultaneous = model.predict_window(x, w)
        torch.testing.assert_close(simultaneous, single, atol=5e-6, rtol=2e-5)
        x[1:] = torch.randn_like(x[1:]) * 25
        torch.testing.assert_close(
            model.predict_window(x, w)[0], single[0], atol=5e-6, rtol=2e-5
        )

    @torch.no_grad()
    def test_dlinear_trend_and_residual(self):
        model = DLinearModel().eval()
        x = model.hist_proj(self.history.reshape(-1, 96, 14))
        residual, trend = model.core.decompsition(x)
        expected = torch.nn.functional.avg_pool1d(
            torch.nn.functional.pad(x.transpose(1, 2), (12, 12), mode="replicate"),
            25,
            stride=1,
        ).transpose(1, 2)
        torch.testing.assert_close(trend, expected)
        torch.testing.assert_close(residual + trend, x)
        estimates = model.core.Linear_Trend(
            trend.transpose(1, 2)
        ) + model.core.Linear_Seasonal(residual.transpose(1, 2))
        torch.testing.assert_close(estimates.transpose(1, 2), model.core(x))

    def test_training_gradients(self):
        for cls in (DLinearModel, ITransformerModel, TimesNetModel, TimeMixerModel):
            with self.subTest(model=cls.__name__):
                model = cls().train()
                y = model.predict_window(self.history, self.future)
                y.square().mean().backward()
                self.assertTrue(torch.isfinite(model.target_proj.weight.grad).all())
                grads = [p.grad for p in model.core.parameters() if p.grad is not None]
                self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)


if __name__ == "__main__":
    unittest.main()
