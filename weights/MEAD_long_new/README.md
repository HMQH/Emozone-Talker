# MEAD_long_new — SZ-PAB + CIT-AE, fine iteration 10,000

See the [repository README](../../README.md#pretrained-model) for downloads, data requirements, and rendering commands. This model was trained on the [MEAD_long_new source video](../../media/MEAD_long_new.mp4), using frames 0–5,508 for training and 5,509–6,059 for validation.

The snapshot is subject-specific. `render.py` loads the complete `point_cloud/iteration_10000/` directory. `chkpnt10000.pth` is the full training checkpoint. CIT-AE uses the `main_scalar`/`shared` encoder with an eight-frame window. `sz_regions.pt` supplies its canonical SZ-PAB regions.

All binary tensors are copied unchanged from the source experiment. `cfg_args` retains recorded settings with machine-specific paths replaced by repository-relative paths. Verify all files with `sha256sum -c SHA256SUMS` from this directory. Raw MEAD assets and teacher checkpoints are not included. The existing [repository license](../../LICENSE.md) is retained; this release does not add a separate permissive weight license.
