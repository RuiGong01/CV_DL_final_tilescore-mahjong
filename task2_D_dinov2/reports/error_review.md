# Review of selected official test disagreements

The six highest-confidence errors are shown for 5-shot seed 0. The full-data examples are the six highest-confidence errors after excluding those first six crop IDs. Since these cases were selected by confidence, the observations do not estimate how often each problem occurs in the test set. Reference labels were kept for scoring.

| Run | Crop ID | Reference → prediction | Observation |
|---|---|---|---|
| 5-shot | `test_im155_a1127` | 3s → 4s | Three bamboo marks are visible. The crop is slightly soft and includes the edge of a neighboring tile. |
| 5-shot | `test_im52_a379` | 7p → 6p | The seven circles are visible. The model confused two visually similar circle tiles. |
| 5-shot | `test_im175_a1382` | 6m → 8m | The rotated tile has a small black numeral and a large shared red suit character. |
| 5-shot | `test_im75_a451` | 8s → 5p | The main face shows five circles with neighboring tiles at the edges. The reference label warrants review. |
| 5-shot | `test_im71_a415` | 2s → 4s | Two bamboo marks are clearly visible in this crop. |
| 5-shot | `test_im80_a488` | 7p → 6p | The second example also shows seven circles on the main tile. |
| All | `test_im24_a254` | 1s → 2s | Only part of the bamboo face is inside the crop. The crop alone is insufficient to confirm the complete symbol. |
| All | `test_im163_a1249` | 3z → 1z | The cut-off wind glyph appears consistent with East. Check the original box and tile before relabeling. |
| All | `test_im197_a1568` | 7p → 6p | The crop cuts off part of the green circles at the lower-left edge. |
| All | `test_im161_a1212` | 4s → 5z | The central tile has a rectangular frame and blank interior, consistent with the dataset’s White Dragon. The reference label warrants review. |
| All | `test_im167_a1294` | 9s → 9p | The main tile appears to contain nine circles. Multiple neighbors enter the crop and the reference label warrants review. |
| All | `test_im155_a1140` | 5m → 7m | The visible numeral is blurred and part of the tile is outside the crop. |
