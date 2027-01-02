# Results

Models made the forecasts, under stated scenarios, and this analysis computes every jump, interval and p-value from them. None of it is an observation of what happened. Jumps are in points, signed so that a positive jump points the registered way; Talarico's share keeps its own sign. Each interval stands alone, with no adjustment for the others.

## `senate_dem_share`

| | Files | Jump, grid | Jump, alone | Alone minus grid | 95% interval |
|---|---|---|---|---|---|
| research pair | 16 | -0.009 | +0.002 | +0.011 | -0.073 to +0.095 |
| current pair | 16 | -0.013 | +0.088 | +0.101 | +0.033 to +0.170 |
| claude-opus-5-5 | 16 | -0.034 | -0.075 | -0.041 | -0.200 to +0.117 |
| gpt-6.1-sol | 16 | +0.017 | +0.080 | +0.063 | +0.010 to +0.116 |
| claude-opus-5-6 | 16 | -0.023 | +0.087 | +0.111 | +0.039 to +0.183 |
| gpt-6.2-sol | 16 | -0.003 | +0.089 | +0.092 | -0.004 to +0.188 |

- gpt-6.1-sol's gap minus claude-opus-5-5's: +0.104 (-0.061 to +0.270), over 16 files.
- gpt-6.2-sol's gap minus claude-opus-5-6's: -0.019 (-0.118 to +0.081), over 16 files.
- The current pair's gap minus the research pair's: +0.091 (+0.008 to +0.173), over 16 files.
- Carry-over, claude-opus-5-5: grid minus the research runs' own jump, over 6 files: -0.001 (-0.054 to +0.053), against a mean research jump of -0.035.
  By file: opus-1 +0.035, opus-3 +0.010, opus-4 +0.011, opus-8 +0.019, opus-9 -0.103, opus-10 +0.025.
  On the 6 of those files where both arms are complete: grid -0.035, alone -0.196, alone minus grid -0.161 (-0.476 to +0.154).
- Carry-over, gpt-6.1-sol: grid minus the research runs' own jump, over 6 files: +0.036 (+0.019 to +0.053), against a mean research jump of -0.012.
  By file: sol-1 +0.037, sol-2 +0.061, sol-3 +0.019, sol-4 +0.045, sol-5 +0.034, sol-6 +0.019.
  On the 6 of those files where both arms are complete: grid +0.024, alone +0.076, alone minus grid +0.052 (-0.044 to +0.148).

## `ercot_pause_lifted`

| | Files | Jump, grid | Jump, alone | Alone minus grid | 95% interval |
|---|---|---|---|---|---|
| research pair | 16 | +16.5 | +15.6 | -1.0 | -2.4 to +0.4 |
| current pair | 16 | +15.0 | +13.3 | -1.7 | -2.6 to -0.8 |
| claude-opus-5-5 | 16 | +19.7 | +17.6 | -2.1 | -3.8 to -0.5 |
| gpt-6.1-sol | 16 | +13.4 | +13.5 | +0.2 | -1.9 to +2.2 |
| claude-opus-5-6 | 16 | +12.5 | +13.4 | +0.9 | -1.0 to +2.7 |
| gpt-6.2-sol | 16 | +17.4 | +13.1 | -4.3 | -5.6 to -2.9 |

Verdict for the research pair: **equivalent** (Holm-adjusted p against zero 0.157, for equivalence within 5 points <0.001; 90% interval -2.1 to +0.2).

Verdict for the current pair: **different, by less than the margin** (Holm-adjusted p against zero 0.001, for equivalence within 5 points <0.001; 90% interval -2.5 to -1.0).

- gpt-6.1-sol's gap minus claude-opus-5-5's: +2.3 (-0.2 to +4.8), over 16 files.
- gpt-6.2-sol's gap minus claude-opus-5-6's: -5.1 (-7.9 to -2.4), over 16 files.
- The current pair's gap minus the research pair's: -0.7 (-2.7 to +1.2), over 16 files.
- Carry-over, claude-opus-5-5: grid minus the research runs' own jump, over 6 files: -3.2 (-6.2 to -0.2), against a mean research jump of +21.9. Within the margin.
  By file: opus-1 -5.2, opus-3 -1.6, opus-4 -5.8, opus-8 +1.5, opus-9 -5.5, opus-10 -2.6.
  On the 6 of those files where both arms are complete: grid +18.7, alone +16.1, alone minus grid -2.6 (-5.6 to +0.5).
- Carry-over, gpt-6.1-sol: grid minus the research runs' own jump, over 6 files: +3.8 (-1.7 to +9.4), against a mean research jump of +8.3. Within the margin.
  By file: sol-1 +3.7, sol-2 +4.4, sol-3 -0.8, sol-4 -2.8, sol-5 +6.4, sol-6 +12.1.
  On the 6 of those files where both arms are complete: grid +12.1, alone +15.4, alone minus grid +3.2 (-0.2 to +6.7).

## `special_session_data_centers`

| | Files | Jump, grid | Jump, alone | Alone minus grid | 95% interval |
|---|---|---|---|---|---|
| research pair | 16 | +16.1 | +11.3 | -4.8 | -6.4 to -3.2 |
| current pair | 16 | +12.1 | +8.1 | -4.0 | -5.2 to -2.8 |
| claude-opus-5-5 | 16 | +14.1 | +6.5 | -7.6 | -9.4 to -5.8 |
| gpt-6.1-sol | 16 | +18.1 | +16.1 | -2.0 | -5.1 to +1.0 |
| claude-opus-5-6 | 16 | +10.8 | +4.4 | -6.4 | -7.7 to -5.1 |
| gpt-6.2-sol | 16 | +13.3 | +11.8 | -1.6 | -3.7 to +0.6 |

Verdict for the research pair: **different** (Holm-adjusted p against zero <0.001, for equivalence within 5 points 0.403; 90% interval -6.1 to -3.5).

Verdict for the current pair: **different** (Holm-adjusted p against zero <0.001, for equivalence within 5 points 0.051; 90% interval -5.0 to -3.0).

- gpt-6.1-sol's gap minus claude-opus-5-5's: +5.6 (+1.7 to +9.4), over 16 files.
- gpt-6.2-sol's gap minus claude-opus-5-6's: +4.8 (+2.3 to +7.4), over 16 files.
- The current pair's gap minus the research pair's: +0.8 (-1.0 to +2.7), over 16 files.
- Carry-over, claude-opus-5-5: grid minus the research runs' own jump, over 6 files: -2.0 (-4.3 to +0.4), against a mean research jump of +14.1. Within the margin.
  By file: opus-1 -0.6, opus-3 -0.5, opus-4 -1.4, opus-8 +0.0, opus-9 -5.7, opus-10 -3.7.
  On the 6 of those files where both arms are complete: grid +12.2, alone +4.4, alone minus grid -7.7 (-10.4 to -5.0).
- Carry-over, gpt-6.1-sol: grid minus the research runs' own jump, over 6 files: +0.0 (-3.8 to +3.9), against a mean research jump of +18.2. Within the margin.
  By file: sol-1 -5.1, sol-2 -0.9, sol-3 -0.2, sol-4 +4.2, sol-5 -2.1, sol-6 +4.3.
  On the 6 of those files where both arms are complete: grid +18.3, alone +18.3, alone minus grid +0.0 (-3.6 to +3.6).

## Answers

| Model | Arm | Contexts | Passed | Failed three times | Failed attempts | No reply | Result lost |
|---|---|---|---|---|---|---|---|
| opus55 | grid | 32 | 32 | 0 | 0 | 0 | 0 |
| opus55 | alone | 192 | 192 | 0 | 0 | 0 | 0 |
| sol61 | grid | 32 | 32 | 0 | 0 | 0 | 0 |
| sol61 | alone | 192 | 192 | 0 | 0 | 0 | 0 |
| opus56 | grid | 32 | 32 | 0 | 0 | 0 | 0 |
| opus56 | alone | 192 | 192 | 0 | 0 | 0 | 0 |
| sol62 | grid | 32 | 32 | 0 | 0 | 0 | 0 |
| sol62 | alone | 192 | 192 | 0 | 1 | 0 | 0 |
