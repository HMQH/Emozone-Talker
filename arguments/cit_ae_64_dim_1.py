from pathlib import Path
import runpy


base = runpy.run_path(str(Path(__file__).with_name('sz_pab_64_dim_1.py')))
ModelHiddenParams = dict(base.get('ModelHiddenParams', {}))
OptimizationParams = dict(base.get('OptimizationParams', {}))
ModelParams = dict(base.get('ModelParams', {}))
TrainingParams = dict(base.get('TrainingParams', {}))

ModelHiddenParams.update(
    au_temporal_mode='shared',
    au_window_size=8,
    au_temporal_hidden=128,
    au_shared_dim=64,
)
ModelParams.update(
    eval=True,
    au_clip_manifest=(
        '/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/'
        'MEAD_long_new/clip_boundaries.json'),
    custom_au_clip_manifest='',
    au_allow_single_clip=False,
)
