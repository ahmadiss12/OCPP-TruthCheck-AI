# Contributing to TruthCheck

Create your own branch from main. Commit each reviewed group separately and push it to the same branch. Open one pull request per branch.

| Round | Omar on `omar/data-app` | Ahmad on `ahmad/models` |
| --- | --- | --- |
| 1 | Parse sessions and extract features | Prepare labels and simulated examples |
| 2 | Replay five-minute windows and test the parser | Train and compare prediction models |
| 3 | Connect the dashboard and launchers | Evaluate thresholds, reports and tests |

The two branches depend on each other. Merge the models branch first. Then merge the latest main into the dashboard branch, run the tests and try the demo before the final merge. Preserve individual commits when merging.

## Keep private data local

This repository is public. Keep original workbooks, customer logs, identifiers, local analysis results, secrets and presentation files outside Git. Only include examples you have permission to redistribute. Check every staged file with `git diff --cached` before committing. Review binary files separately.
