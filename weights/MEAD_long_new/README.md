# MEAD_long_new — SZ-PAB + CIT-AE, fine iteration 10,000

See the [repository README](../../README.md#released-example-mead_long_new-iteration-10000) for data requirements and rendering commands.

The snapshot is subject-specific. `render.py` loads the complete `point_cloud/iteration_10000/` directory. `chkpnt10000.pth` is the full training checkpoint. CIT-AE uses the `main_scalar`/`shared` encoder with an eight-frame window. `sz_regions.pt` supplies its canonical SZ-PAB regions.

All binary tensors are copied unchanged from the source experiment. `cfg_args` retains recorded settings with machine-specific paths replaced by repository-relative paths. Verify all files with `sha256sum -c SHA256SUMS` from this directory. Raw MEAD assets and teacher checkpoints are not included. The existing [repository license](../../LICENSE.md) is retained; this release does not add a separate permissive weight license.
