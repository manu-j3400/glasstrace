"""profile_to_card puts the profile in a real Metaflow run's card."""

import base64
import os
import re
import subprocess
import sys
import textwrap

import pytest
import torch
import torch.nn as nn

import glasstrace

pytest.importorskip("metaflow")
from glasstrace.metaflow_card import card_components  # noqa: E402

FLOW = textwrap.dedent(
    """
    from metaflow import FlowSpec, card, step

    class ProfiledFlow(FlowSpec):
        @card
        @step
        def start(self):
            import torch
            import torch.nn as nn
            from glasstrace.metaflow_card import profile_to_card

            model = nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 4))
            with profile_to_card(model, top_n=2):
                model(torch.randn(1, 5, 8))  # prefill-shaped
                model(torch.randn(1, 1, 8))  # decode-shaped
            self.next(self.end)

        @step
        def end(self):
            pass

    if __name__ == "__main__":
        ProfiledFlow()
    """
)


def test_components_cover_phases():
    model = nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 4))
    with glasstrace.profile(model) as p:
        model(torch.randn(1, 5, 8))
        model(torch.randn(1, 1, 8))
        model(torch.randn(1, 1, 8))
    kinds = [type(c).__name__ for c in card_components(p, top_n=2)]
    # summary, chart, then a heading and a table per phase
    assert kinds == ["Markdown", "VegaChart", "Markdown", "Table", "Markdown", "Table"]
    summary = card_components(p)[0]._text
    assert "prefill" in summary and "decode" in summary and "over 2 tokens" in summary


def test_empty_profile_renders_a_note():
    [only] = card_components(glasstrace.ProfileResult())
    assert "No events recorded" in only._text


def test_card_in_a_real_run(tmp_path):
    (tmp_path / "flow.py").write_text(FLOW)
    env = {
        **os.environ,
        "USERNAME": "test",
        "METAFLOW_DEFAULT_METADATA": "local",
        "METAFLOW_DEFAULT_DATASTORE": "local",
    }
    run = subprocess.run(
        [sys.executable, "flow.py", "run"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stdout + run.stderr

    check = textwrap.dedent(
        """
        from metaflow import Flow, namespace
        from metaflow.cards import get_cards
        namespace(None)
        task = Flow("ProfiledFlow").latest_run["start"].task
        [c] = get_cards(task)
        print(c.get())
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", check],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    # The card's content is base64 JSON inside the page: window.__MF_DATA__["id"] = "...".
    [blob] = re.findall(r'__MF_DATA__\[".+?"\] = "([A-Za-z0-9+/=]+)"', out.stdout)
    html = base64.b64decode(blob).decode()
    assert "per-layer inference profile" in html
    assert "slowest 2 modules" in html
    assert "% of phase" in html
    assert '"type": "vegaChart"' in html  # the bar chart made it into the card
