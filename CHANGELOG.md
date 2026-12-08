# Changelog — V4-NS

## 0.2.2 — 2026-12-08

- fix a Python 3.12-only nested f-string in `Body/core.py`; the package now
  parses on Python 3.10/3.11 (CI was failing on 3.10)
- no behavioral change

## 0.2.1 — 2026-12-08

- every learned-method use now writes an explicit `method_used` record with the
  observed `v4_delta`
- a use without +2 writes `method_retired` (`reason=no_resolution_on_use`) and
  the method is not selected again
- 2 more tests (125 total, 114 V4 + 11 NS)

## 0.2.0 — 2026-12-08

- write a hypothesis' judged consequence back into MethodBook as a method
  (`source=neural`): +2 → resolution, −1 → contradiction, 0 → None
- symbolic side reuses positive-value learned methods, demotes a method that
  stops producing +2
- 2 more tests (123 total, 114 V4 + 9 NS)
- experiment rerun: random 13/20, imitation 20/20

## 0.1.0 — 2026-12-08

- first experimental branch: symbolic-first seam, neural proposals only when no
  open adjacent gap exists
- 3x3 grid, linear softmax proposer, imitation warm start
- hypothesis recorded as an R event, never as an A/N claim
- 7 tests; V4 core unchanged (121 total)
