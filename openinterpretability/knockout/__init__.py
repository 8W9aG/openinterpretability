"""Attention-edge knockout: which source position carries an answer (#5059).

Geva et al. (2023, §5) block the answer position's attention to chosen source positions in
a window of layers. Then they read the change in the prediction.

- :mod:`.mask`: the block, an edit of each layer's attention mask.
- :mod:`.measure`: the answer's cut in each window, and the source positions.
"""
