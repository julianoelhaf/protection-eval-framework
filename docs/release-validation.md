# Release validation

GitHub Actions exercises synthetic data. Before a release or a change to study behavior,
record the commit, Python and dependency versions, data identity, commands, and results
for the following checks. Use the cluster's current resource and dataset-access rules.

1. Run the 20 ms reference recipe from the original PROTECT-90 files as described in
   [runs/README.md](../runs/README.md#reproduce-the-20-ms-mlp-cell-from-protect-90).
   Review the resulting fold assignments and comparison report against the archived evidence.
2. Run representative classification and localization configurations from the
   [controlled-comparison profile](../runs/README.md#controlled-comparison-of-fault-classification-and-localization).
   Record the data and window settings along with the outputs.
3. Run a small Slurm launcher smoke in the intended environment. Set `FRAMEWORK_CONDA_ENV`
   if the environment name differs from the launchers' default.
4. If the release affects CNN or MOMENT support, run a separate smoke on a suitable GPU
   environment. GitHub-hosted CI does not validate those workloads.

Compare scientific results using the documented study protocol and tolerances. A passing
synthetic CI run by itself does not establish that the full-data results were reproduced.
