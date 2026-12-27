# Learning stack

## Call stack

- **Root goal:** move the thesis code from Julia to Rust, fix its weak points and build on its strong ones
  - **Active task:** step 2, build the four portfolios in Rust (distortion weights and bid first, optimizer choice still open)
    - **Current tangent:** none

Done: step 1, relearn the thesis with the [refresher](https://claude.ai/artifact/NUFsqYdsCcTN2vVChyoZa8). Next: step 3, redo the study fairly. Step 4, strengthen what survives.

## Decision log

| Date | Decision | Tradeoff |
| --- | --- | --- |
| 2026-12-26 | Move from Julia to Rust | Fewer ready-made statistics tools, so some parts must be written by hand |
| 2026-12-27 | Keep Rust after weighing Python, because learning Rust is a goal | Slower to build than Python, with fewer ready-made libraries |
| 2026-12-27 | Nika writes the maths in Rust from exercises with tests; Claude writes the plumbing | Slower, but teaches the most Rust |
| 2026-12-26 | Drop Knitro for free solvers | Tested without short selling only |
| 2026-12-26 | Relearn the theory before porting | Slower start |

## Risk and assumption ledger

- The conic "reward" is computed after average returns are removed, so it is not expected return.
- `simulationStudy.jl` uses the day after the portfolio date for both choosing weights and scoring final values.
- `data/StudyStocks` only covers companies with prices for all of 2007-2021 (survivorship bias).
- The study has no equal-split baseline, trading costs or error ranges.
- `HeaderFile.jl` loads `implied_moments.jl` and `CPT_Optimization.jl`, which were deleted in 251b7fb.
- Replacing Knitro for portfolios with short selling is untested.
- High stress levels are unstable. With 10,000 simulated months, changing only the random seed moved about 29% of the portfolio at gamma = 5, 5% at gamma = 1 and 3% at gamma = 0.14 (average of 20 portfolios, 5 seeds each, resampled historical days, no short selling).
- When stocks are comonotone the gap is 0 for every choice of weights, so at alpha = 1 the optimizer has nothing to choose between.
- The concentration index only looks at weights. It does not show whether risk is spread.

## Ideas to test in step 4

- Keep average returns in and use alpha below 1. An extra return c on a stock with weight w then adds (1 - alpha) * w * c to the score, so expected return counts. At alpha = 1 it cancels exactly. Risk: average returns are hard to estimate from past prices.
