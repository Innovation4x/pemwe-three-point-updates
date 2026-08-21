# T23 fixed-support one-shot external consistency check

This protocol evaluates one narrow question on the response-unopened T23
PEMWE curve: whether a response-independent finite-audit-support prediction-
variance factor orders the held-out error of exactly three same-curve current
anchors in the same direction as the retrospective benchmark.

The protocol is intentionally two-stage. The current-only stage retains the
workbook's decoded current scale, constructs even/odd complementary menus and
freezes every three-current candidate on fold-identical audit support without
reading response values. Only a separately hash-bound authorization can enable
the one response-stage attempt. A valid result is reported continuously,
including a finite constant-error outcome for which Spearman rho is undefined
and both prespecified contrasts are zero. No population P value, independent-
laboratory claim, confirmation label or physical-current-unit claim is made
from this one source and one curve.

The current-only attempt is complete and cannot be repeated. Its frozen
artifacts are independently checked by
`t23_pre_response_lineage_checker.py`; the resulting
`PRE_RESPONSE_LINEAGE_CHECK_RECEIPT.json` binds all 572 candidates, the two
13-level audit supports and the complete pre-response hash chain. No numeric
voltage response has been decoded, exposed, retained or analysed, and this
state is not a scientific validation result.

Only the integrity-gated response entrypoint is active:

```text
python t23_response_guard.py --response
```

The response command fails before workbook access unless a separately created
`RESPONSE_AUTHORIZATION.json` uses schema
`t23-one-way-response-authorization-v2` and exactly binds the final outcome
lock, integrity addendum, lineage-check receipt and the explicit coordinate
list `B3:B28`. The authorization must name this response guard, prohibit the
legacy entrypoint and authorize one terminal attempt with no retry. The
original `t23_fixed_support_one_shot.py --response` entrypoint is superseded
and is not authorized for response execution.

After authorization, the guard writes a global claim before any response
access. Every post-claim exception is terminalized. A completed result is
possible only after the full 572-row candidate ledger has been written
atomically; its SHA-256, byte count and row count are then bound into the
terminal result.
