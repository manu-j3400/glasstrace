"""GlasstraceCallback with a real Lightning Trainer on CPU."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

L = pytest.importorskip("lightning.pytorch")

from glasstrace.lightning import GlasstraceCallback, _stage_path  # noqa: E402


class TinyNet(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.norm = nn.LayerNorm(8 * 8 * 8)
        self.head = nn.Linear(8 * 8 * 8, 4)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        return self.head(self.norm(h))

    def training_step(self, batch, batch_idx):
        x, y = batch
        return nn.functional.cross_entropy(self(x), y)

    def validation_step(self, batch, batch_idx):
        x, y = batch
        self.log("val_loss", nn.functional.cross_entropy(self(x), y))

    def test_step(self, batch, batch_idx):
        x, y = batch
        self.log("test_loss", nn.functional.cross_entropy(self(x), y))

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        return self(batch[0])

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _loader(n=20, batch_size=4):
    x = torch.randn(n, 3, 8, 8)
    y = torch.randint(0, 4, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def _trainer(cb, **kw):
    return L.Trainer(
        callbacks=[cb],
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        **kw,
    )


def test_predict_records_every_layer_after_skipped_batches():
    cb = GlasstraceCallback(stages=("predict",), skip_batches=2, print_report=False)
    model = TinyNet()
    preds = _trainer(cb).predict(model, dataloaders=_loader(n=20, batch_size=4))

    assert len(preds) == 5
    assert cb.batches["predict"] == 3
    paths = {e.module_path for e in cb.results["predict"].events}
    assert paths == {"conv", "norm", "head"}
    # One call per layer per recorded batch.
    assert len(cb.results["predict"].events) == 3 * 3

    report = cb.report("predict")
    assert "batches recorded: 3" in report
    assert "Slowest 3 layers" in report
    assert "Conv2d" in report and "By layer type" in report
    assert "prefill" not in report


def test_hooks_are_removed_after_the_stage():
    cb = GlasstraceCallback(stages=("predict",), skip_batches=0, print_report=False)
    model = TinyNet()
    _trainer(cb).predict(model, dataloaders=_loader(n=8))
    n = len(cb.results["predict"].events)
    with torch.no_grad():
        model(torch.randn(2, 3, 8, 8))
    assert len(cb.results["predict"].events) == n
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_validation_during_fit_skips_sanity_check_and_keeps_last_epoch():
    cb = GlasstraceCallback(stages=("validate",), skip_batches=0, print_report=False)
    trainer = _trainer(cb, max_epochs=2, num_sanity_val_steps=2, limit_train_batches=2)
    trainer.fit(TinyNet(), train_dataloaders=_loader(n=8), val_dataloaders=_loader(n=12))
    # 12 samples / batch 4 = 3 validation batches per epoch; sanity check not counted.
    assert cb.batches["validate"] == 3
    assert len(cb.results["validate"].events) == 3 * 3


def test_test_stage_and_unprofiled_stages():
    cb = GlasstraceCallback(stages=("test",), skip_batches=1, print_report=False)
    trainer = _trainer(cb)
    model = TinyNet()
    trainer.test(model, dataloaders=_loader(n=12))
    trainer.predict(model, dataloaders=_loader(n=8))
    assert set(cb.results) == {"test"}
    assert cb.batches["test"] == 2


def test_all_batches_skipped_records_nothing(capsys):
    cb = GlasstraceCallback(stages=("predict",), skip_batches=10, print_report=True)
    _trainer(cb).predict(TinyNet(), dataloaders=_loader(n=8))
    assert cb.batches["predict"] == 0
    assert cb.results["predict"].events == []


def test_html_report_per_stage(tmp_path):
    out = tmp_path / "report.html"
    cb = GlasstraceCallback(
        stages=("predict",), skip_batches=0, print_report=False, html_path=str(out)
    )
    _trainer(cb).predict(TinyNet(), dataloaders=_loader(n=8))
    assert (tmp_path / "report.predict.html").exists()


def test_bad_arguments():
    with pytest.raises(ValueError, match="unknown stage"):
        GlasstraceCallback(stages=("fit",))
    with pytest.raises(ValueError, match="skip_batches"):
        GlasstraceCallback(skip_batches=-1)


def test_stage_path():
    assert _stage_path("out/report.html", "predict") == "out/report.predict.html"
    assert _stage_path("report", "test") == "report.test"
    assert _stage_path("dir.v2/report", "validate") == "dir.v2/report.validate"
