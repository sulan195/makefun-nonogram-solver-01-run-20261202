# nonogram-solver-01-run-20261202

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty ($150 in USDC).

## What it does

One program, `main.ts`, answers all 10 instances of a set in a single run: it reads
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` (`#` filled, `.` empty).

Solver: exact per-line DP (forward/backward placement feasibility) propagated to a
fixed point, then full probing (every unknown cell tried both ways), then depth-first
search branching on whole-line placements (the line with the fewest consistent
placements first), falling back to single-cell branching. Search is budgeted by
counted work (line solves), never by the wall clock, so two runs are byte-identical.
Puzzles are guaranteed to need search (line solving alone cannot finish them), and any
grid satisfying every clue scores full points.

## Run

```sh
node main.ts
```

With custom directories (as the local grader does):

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Requires Node 22+. No dependencies, no network, no secrets.

## License

MIT — see [LICENSE](LICENSE).
