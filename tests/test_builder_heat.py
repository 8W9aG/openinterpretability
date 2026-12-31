from openinterpretability.builder.figures.heat import Attended, token_heat
from openinterpretability.core.analysis.examples import ActivatingExample


def _example(n: int, peak: int, attends_to=(), attention_weights=()) -> ActivatingExample:
    tokens = [f"t{i}" for i in range(n)]
    activations = [1.0 if i == peak else 0.0 for i in range(n)]
    return ActivatingExample(
        text=" ".join(tokens),
        tokens=tokens,
        activations=activations,
        max_activation=1.0,
        max_token_index=peak,
        attends_to=list(attends_to),
        attention_weights=list(attention_weights),
    )


def test_token_heat_default_window_clipping_and_attention_weights():
    wide = token_heat(_example(40, peak=35), scale=1.0)
    assert len(wide.window) == 35 and wide.window[0].text == "t5"
    assert wide.clipped_start is True and wide.clipped_end is False

    clipped_at_one = token_heat(_example(6, peak=3), scale=1.0, before=2, after=1)
    assert clipped_at_one.clipped_start is True
    assert clipped_at_one.window[0].text == "t1"

    unclipped = token_heat(_example(6, peak=2), scale=1.0, before=2, after=1)
    assert unclipped.clipped_start is False

    attended = token_heat(
        _example(4, peak=2, attends_to=[0, 2], attention_weights=[0.25, 0.75]), scale=1.0
    )
    assert attended.attended == [Attended("t0", 0.25, -2), Attended("t2", 0.75, 0)]
