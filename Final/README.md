# CS5491 final experiments

The project evaluates whether modeling the FFN identity shortcut improves training-free Transformer architecture ranking and selection. The final run compares the residual-aware scorer and shared-branch ablation with original NSC, original NSC plus a standalone identity score, a positional heuristic, parameter count, reference FLOPs, and random selection.

| Deliverable | Location |
| --- | --- |
| Four-page final report | [CS5491_RA_NSC_Final_Report.pdf](../output/pdf/CS5491_RA_NSC_Final_Report.pdf) |
| Held-out ranking and all eight test-PPL selection settings | [final.json](results/final.json) |
| Development ranking and all eight validation-PPL selection settings | [development.json](results/development.json) |
| 16/32/64-draw comparison on development only | [development_sensitivity.json](results/development_sensitivity.json) |
| Zero and weak branch, SVD, layer reorder and higher-draw checks | [mechanism.json](results/mechanism.json) |
| Small synthetic causal decoder feasibility pilot | [decoder_pilot.json](results/decoder_pilot.json) |
| Frozen settings, environment and evaluator commit | [freeze.json](freeze.json), [frozen-inputs.sha256](frozen-inputs.sha256) |

## Reproduce the experiments

Run from the repository root. The archive is bundled and runs on CPU. The archived final experiments used CPython 3.12.7, NumPy 2.4.2 with Accelerate, and a 16 GB Apple M1 MacBook Pro. The milestone's NumPy 2.3.5 pin remains in the root requirements file. The comparison of the new development results with the milestone archive reproduced the existing ranking and selection metrics exactly.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.4.2
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=nsc-starter
replay_dir=$(mktemp -d)

shasum -a 256 -c Final/frozen-inputs.sha256
python nsc-starter/check_starter.py
python Milestone/check_residual.py --output "$replay_dir/mechanism.json"
python nsc-starter/evaluate.py --split development --output "$replay_dir/development.json"
python Final/check_sensitivity.py --output "$replay_dir/development_sensitivity.json"
python nsc-starter/evaluate.py --split final --output "$replay_dir/final.json"
~~~

Both checks should print PASS. Each panel should contain 100 architectures, seven ranking methods, and eight budget/k rows with eight selection methods. Expect about three minutes per production panel and roughly twice that for the sensitivity run on the recorded machine. Compare ranking and selection results with the archived JSON, allowing for floating-point differences across environments. Timings vary with machine and load. RA's first pass computes both FFN estimates, while ablation timing reflects cache reuse.

The optional feasibility pilot used PyTorch 2.15.0 with Python 3.11.16. Its 40 timed optimization steps use a two-block decoder on synthetic inputs. Peak process RSS includes framework and allocator memory. The source archive does not reconstruct the data or exact training protocol needed for a matched trained panel.

~~~sh
python -m pip install torch==2.15.0
python Final/time_decoder.py --output "$replay_dir/decoder_pilot.json"
~~~

Regenerate the four-page report using Matplotlib 3.11.1 and the regular and bold Times New Roman TTFs. The example shows the macOS font directory. The default uses the checked-in results. Add --results-dir to use re-run JSONs in the temporary directory.

~~~sh
python -m pip install matplotlib==3.11.1
python Final/build_report.py --font-dir '/System/Library/Fonts/Supplemental' \
  --output "$replay_dir/CS5491_RA_NSC_Final_Report.pdf"
~~~

## Interpretation

| Method | Final Spearman ρ | Final Kendall τ-b | Matched Kendall τ-b |
| --- | ---: | ---: | ---: |
| Original NSC | 0.96594 | 0.84323 | 0.32973 |
| NSC + identity bonus | 0.96390 | 0.83960 | 0.35135 |
| Residual-aware | 0.97794 | 0.88364 | 0.38378 |
| Shared-branch ablation | 0.97793 | 0.88283 | 0.35135 |

The shared-branch ablation reproduced nearly all of the overall ranking gain over original NSC. The residual-aware score increased concordance from 125 to 128 of 185 size-matched pairs relative to the ablation. The residual-aware score, original NSC and the ablation had identical test-PPL regret in all eight budget settings.

On the development split, the residual-aware and ablation scores tied on matched τ-b at 16 and 64 draws. The small residual-aware lead at 32 draws therefore depends on the estimation sample count.

The final split holds out architectures from the same source archive. The restricted pair statistic uses equal hidden width and a smaller/larger parameter ratio of at least 0.90. Pairs can overlap and remaining architecture characteristics can differ. The random-trial variation covers selection and score ties. Every architecture has a single archived training outcome.
