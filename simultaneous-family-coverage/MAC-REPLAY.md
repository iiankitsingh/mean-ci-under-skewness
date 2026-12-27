# Apple M1 replay verification

Independently executed on Apple M1 with CPython 3.12.15, NumPy 2.5.5 and SciPy 1.18.1. From the extension directory, the frozen protocol checksum and all original authored extension checksum records passed before the replay. The five unit controls passed.

Two fresh, non-destructive runs used separate temporary output directories with the fixed protocol. The independent CDF/sufficient-statistic audit passed on both, checking 540,000 family-method indicators, 3,060,000 marginal-method indicators, 594 aggregate fields and nine independence-product controls per run. Both generated files matched each other and the original Linux CPython 3.12.16 outputs byte for byte:

| Aggregate file | SHA-256 |
| --- | --- |
| summary.csv | `eef416269d89119065ee24464e85d5f3f103cac20f2fc848fb490cb928cd7ca0` |
| paired.csv | `bf4a3abeea22aeda6d1ea391ac9aff03cba3580b2f0c81108283502325898c36` |

The frozen protocol SHA-256 remains `5622a12a7489b6d545f4ce81a2566e09ecedeab02834d21abb4d763f18d52c68`. No historical parent data, code or result files were modified. Only the documentation and extension manifest were updated to record the independent platform replay. These are synthetic methodological controls, not independent real observations, peer review or a universal coverage guarantee.
