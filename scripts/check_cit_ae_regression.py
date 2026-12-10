"""Compare CIT-AE and baseline metric JSON files with fixed engineering thresholds."""
import argparse
import json
import math
from pathlib import Path


RULES = {
    'AUE_Control5': (1, 0.005, 0.05),
    'AU_Jerk_L2': (1, 0.0001, 0.10),
    'Worst10_Sync': (-1, 0.2, 0.0),
    'Avg_Windowed_Sync': (-1, 0.2, 0.0),
    'PSNR': (-1, 0.3, 0.0),
    'LPIPS': (1, 0.005, 0.05),
    'LSE_D': (1, 0.2, 0.0),
}
REQUIRED = {'AUE_Control5', 'AU_Jerk_L2', 'Worst10_Sync', 'Avg_Windowed_Sync'}
META_KEYS = ('subject', 'eval_id', 'validation_source_path', 'iteration',
             'stage', 'frames', 'seed', 'units_id', 'base_model_protocol',
             'split_manifest_hash', 'clip_manifest_hash',
             'temporal_metric_protocol')


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def compare(baseline, candidate):
    bmeta, cmeta = baseline.get('meta', {}), candidate.get('meta', {})
    mismatch = [key for key in META_KEYS if bmeta.get(key) is None or cmeta.get(key) is None or bmeta[key] != cmeta[key]]
    rows, missing, regressed = [], [], []
    bm, cm = baseline.get('metrics', {}), candidate.get('metrics', {})
    for name, (direction, absolute, relative) in RULES.items():
        b, c = bm.get(name), cm.get(name)
        if not finite(b) or not finite(c):
            if name in REQUIRED:
                missing.append(name)
            rows.append({'metric': name, 'status': 'MISSING', 'baseline': b, 'candidate': c})
            continue
        delta = c - b
        threshold = max(absolute, abs(b) * relative)
        bad = direction * delta > threshold
        if bad:
            regressed.append(name)
        rows.append({'metric': name, 'baseline': b, 'candidate': c, 'delta': delta,
                     'threshold': threshold, 'status': 'REGRESSION' if bad else 'WITHIN_THRESHOLD'})
    if mismatch:
        status = 'NON_COMPARABLE'
        advice = '统一输入、split/clip manifest、iteration、stage、单位和评估协议。'
    elif regressed:
        status = 'REGRESSION'
        advice = '保留 T0/前一步模型，在下一个匹配 fine checkpoint 复查。'
    elif missing:
        status = 'INCOMPLETE'
        advice = '补齐必需指标后再判断效果。'
    else:
        status = 'NO_ALERT'
        advice = '当前没有指标超过工程预警阈值，仍需检查视频和后续 checkpoint。'
    return {'status': status, 'meta': cmeta, 'non_comparable_fields': mismatch,
            'missing_required_metrics': missing, 'regressed_metrics': regressed,
            'metrics': rows, 'advice': advice}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(Path(args.baseline).read_text(encoding='utf-8'))
    candidate = json.loads(Path(args.candidate).read_text(encoding='utf-8'))
    report = compare(baseline, candidate)
    (output / 'feedback.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# CIT-AE Regression Feedback', '', f"Status: **{report['status']}**", '', report['advice'], '', '| Metric | Baseline | Candidate | Delta | Status |', '|---|---:|---:|---:|---|']
    for row in report['metrics']:
        lines.append('| {metric} | {baseline} | {candidate} | {delta} | {status} |'.format(
            metric=row['metric'], baseline=row.get('baseline'), candidate=row.get('candidate'),
            delta=row.get('delta'), status=row['status']))
    (output / 'feedback.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return 2 if report['status'] in ('REGRESSION', 'NON_COMPARABLE', 'INCOMPLETE') else 0


if __name__ == '__main__':
    raise SystemExit(main())
