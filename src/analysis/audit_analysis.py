"""Final integrity audit of stage 04. No model inference, no source modification.
Install as src/analysis/audit_analysis.py and run from project root.
"""
import csv
import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "src"))
from legacy_paths import resolve_historical_path, legacy_filename
BASE = ROOT / 'results' / 'statistical_analysis'
DB = BASE / 'analysis.sqlite'
REPORT = BASE / 'analysis_integrity_audit.json'
DOCUMENT = ROOT / 'research' / '04_Анализ_результатов_и_проверка_гипотез.md'
MODES = {'crnn', 'trba', 'abinet', 'parseq', 'svtrv2-s', 'parseq_nar', 'parseq_ar'}

AUDITS = [
    'data_audit.json',
    'statistics/statistics_audit.json',
    'degradation/degradation_audit.json',
    'complementarity/complementarity_audit.json',
    'errors/character_error_audit.json',
    'decoding/decoding_audit.json',
    'final_statistics/final_statistics_audit.json',
    'examples/visual_examples_audit.json',
    'annotation_quality/annotation_quality_audit.json',
    'brightness/brightness_audit.json',
    'figures/final_figures_audit.json',
]
FIGURES = [
    'overall_model_metrics', 'model_specialization',
    'degradation_robustness', 'model_complementarity',
    'character_error_structure', 'decoding_text_length',
    'unexpected_zeros_by_brightness', 'punctuation_sensitivity',
]
EXAMPLES = [
    '01_model_specialization', '02_low_light_degradation',
    '03_resolution_degradation', '04_decoding_transitions',
    '05_unexpected_zeros', '06_shared_failures',
]
CSV_COUNTS = {
    'statistics/model_confidence_intervals.csv': 50,
    'statistics/pairwise_comparisons.csv': 100,
    'statistics/factor_interactions_exploratory.csv': 168,
    'degradation/degradation_transitions.csv': 10,
    'degradation/degradation_model_comparisons.csv': 20,
    'degradation/common_correct_retention.csv': 18,
    'degradation/degradation_recovery_cases.csv': 480,
    'degradation/textzoom_severity_transitions.csv': 15,
    'complementarity/pairwise_error_overlap.csv': 100,
    'complementarity/oracle_combinations.csv': 310,
    'complementarity/correctness_distribution.csv': 60,
    'complementarity/unique_correct_summary.csv': 50,
    'complementarity/correctness_patterns.csv': 320,
    'complementarity/unique_correct_cases.csv': 1341,
    'complementarity/all_models_wrong_cases.csv': 5411,
    'errors/error_severity.csv': 50,
    'errors/edit_operation_summary.csv': 150,
    'errors/common_wrong_comparisons.csv': 100,
    'errors/image_level_character_errors.csv': 168375,
    'decoding/decoding_metrics.csv': 63,
    'decoding/decoding_transitions.csv': 63,
    'final_statistics/targeted_statistical_tests.csv': 16,
    'final_statistics/decoding_length_diagnostics.csv': 5,
    'final_statistics/lstr_zero_diagnostics.csv': 6,
    'annotation_quality/unanimous_disagreement_cases.csv': 893,
    'annotation_quality/annotation_diagnostics_by_factor.csv': 8,
    'annotation_quality/punctuation_sensitivity.csv': 5,
    'brightness/lstr_image_properties.csv': 13176,
    'brightness/ar_effect_by_brightness.csv': 5,
    'brightness/brightness_correlations.csv': 18,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    require(path.is_file(), f'Missing file: {path}')
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_rows(relative):
    with (BASE / relative).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def assert_rows(relative, expected):
    actual = sum(1 for _ in csv_rows(relative))
    require(actual == expected, f'{relative}: expected {expected}, got {actual}')
    return actual


def verify_hashes(hashes, parent):
    for relative, expected in hashes.items():
        path = resolve_historical_path(ROOT, parent / relative)
        require(sha256(path) == expected, f'Hash mismatch: {path}')


def check_document():
    require(DOCUMENT.is_file(), f'Install stage document first: {DOCUMENT}')
    require(DOCUMENT.stat().st_size > 1000, 'Stage document is unexpectedly short')
    return sha256(DOCUMENT)


def main():
    print('=' * 72)
    print('STAGE 04.8 - FINAL AUDIT')
    print('=' * 72)

    doc_hash = check_document()
    db_hash = sha256(DB)
    prior = {rel: load_json(BASE / rel) for rel in AUDITS}
    for rel, item in prior.items():
        require(item.get('status') == 'ok', f'Previous audit not OK: {rel}')
        if 'database_sha256' in item:
            require(item['database_sha256'] == db_hash,
                    f'Database hash differs from {rel}')
        for flag in ('database_unchanged', 'source_csv_unchanged',
                     'original_files_unchanged', 'main_evaluation_unchanged'):
            if flag in item:
                require(item[flag] is True, f'{rel}: {flag} is not true')
        if 'additional_inference' in item:
            require(item['additional_inference'] is False,
                    f'{rel}: additional inference recorded')
        if 'output_hashes' in item:
            verify_hashes(item['output_hashes'], (BASE / rel).parent)
    print(f'Previous block audits: {len(prior)} OK')

    stage03_path = ROOT / 'results' / 'benchmark' / 'stage03_final_audit.json'
    if not stage03_path.is_file():
        stage03_path = stage03_path.with_name('benchmark_integrity_audit.json')
    stage03 = load_json(stage03_path)
    require(stage03.get('status') == 'ok', 'Stage 03 audit not OK')
    original_hashes = prior['data_audit.json']['source_hashes']
    require(len(original_hashes) == 9, 'Unexpected source count')
    verify_hashes(original_hashes, ROOT)
    require(original_hashes['results/gpu_full_v2/parseq/predictions.jsonl'] ==
            original_hashes['results/parseq_e5_v1/ar_refine/predictions.jsonl'],
            'PARSeq duplicate no longer matches')
    print('Stage 03 audit and original files: OK')

    conn = sqlite3.connect(DB.as_uri() + '?mode=ro', uri=True)
    try:
        require(conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok', 'SQLite integrity failed')
        require(not conn.execute('PRAGMA foreign_key_check').fetchall(), 'Foreign key check failed')
        counts = {table: conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
                  for table in ('samples', 'predictions', 'degradation_pairs')}
        require(counts == {'samples': 33675, 'predictions': 235725, 'degradation_pairs': 10959},
                f'Unexpected database counts: {counts}')
        coverage = dict(conn.execute('SELECT predictor, COUNT(*) FROM predictions GROUP BY predictor'))
        require(set(coverage) == MODES and set(coverage.values()) == {33675},
                f'Wrong predictor coverage: {coverage}')
        incomplete = conn.execute('SELECT COUNT(*) FROM (SELECT record_id FROM predictions GROUP BY record_id HAVING COUNT(*) != 7)').fetchone()[0]
        require(incomplete == 0, 'Incomplete predictor coverage')
        e1 = conn.execute("SELECT COUNT(*) FROM samples WHERE variant IN ('single','dark','LR')").fetchone()[0]
        require(e1 == 22716, f'E1 size differs: {e1}')
        pairs = dict(conn.execute('SELECT dataset_id, COUNT(*) FROM degradation_pairs GROUP BY dataset_id'))
        require(pairs == {'LSTR': 6588, 'TextZoom': 4371}, f'Pair counts differ: {pairs}')
        aggregate = {}
        for mode, n, correct, edits, chars, ned in conn.execute('''
            SELECT p.predictor, COUNT(*), SUM(p.exact_match), SUM(p.edit_distance),
                   SUM(s.gt_length), AVG(p.ned)
            FROM predictions p JOIN samples s ON p.record_id=s.record_id GROUP BY p.predictor
        '''):
            aggregate[mode] = {'wa_pct': 100*correct/n, 'cer_pct': 100*edits/chars, 'ned_pct': 100*ned}
            original = prior['data_audit.json']['metrics'][mode]
            for k, v in aggregate[mode].items():
                require(math.isclose(v, original[k], rel_tol=1e-10, abs_tol=1e-10), f'Metric mismatch: {mode}/{k}')
        total_edits = conn.execute("SELECT SUM(edit_distance) FROM predictions WHERE predictor NOT IN ('parseq_nar','parseq_ar')").fetchone()[0]
        require(total_edits == 131297, f'Edit total differs: {total_edits}')
        pattern = conn.execute("SELECT COUNT(*) FROM (SELECT record_id FROM predictions WHERE predictor NOT IN ('parseq_nar','parseq_ar') GROUP BY record_id HAVING SUM(exact_match)=0)").fetchone()[0]
        require(pattern == 5411, f'Shared failure count differs: {pattern}')
        unique = conn.execute("SELECT COUNT(*) FROM (SELECT record_id FROM predictions WHERE predictor NOT IN ('parseq_nar','parseq_ar') GROUP BY record_id HAVING SUM(exact_match)=1)").fetchone()[0]
        require(unique == 1341, f'Unique success count differs: {unique}')
    finally:
        conn.close()
    print('SQLite, sample coverage, pairs, recomputed aggregates: OK')

    table_counts = {r: assert_rows(r, n) for r, n in CSV_COUNTS.items()}
    tests = list(csv_rows('final_statistics/targeted_statistical_tests.csv'))
    significant = sum(float(r['p_holm']) < .05 for r in tests)
    require(significant == 15, f'Unexpected significant test count: {significant}')
    require(all(0 <= float(r['p_raw']) <= float(r['p_holm']) <= 1 for r in tests),
            'Invalid / inconsistent corrected p-values')
    print(f'Core CSV tables: {len(table_counts)} OK; targeted tests: 16 (15 significant)')

    figure_audit = prior['figures/final_figures_audit.json']
    verify_hashes(figure_audit['source_csv_hashes'], BASE)
    verify_hashes(figure_audit['figure_hashes'], BASE / 'figures')
    expected_figures = {f'{name}.{ext}' for name in FIGURES for ext in ('png', 'svg')}
    require({legacy_filename(name) for name in figure_audit['figure_hashes']} == expected_figures, 'Figure inventory mismatch')
    for names, directory in ((EXAMPLES, 'examples'),
                             (['mean_brightness','contrast_std','contrast_p95_p05'], 'brightness')):
        for name in names:
            for ext in ('png', 'svg'):
                p = BASE / directory / f'{name}.{ext}'
                require(p.is_file() and p.stat().st_size > 0, f'Missing/empty visualization: {p}')
    example_records = list(csv_rows('examples/selected_visual_cases.csv'))
    require(len(example_records) == prior['examples/visual_examples_audit.json']['selection_rows'],
            'Example selection row count differs')
    for row in example_records:
        p = BASE / 'examples' / row['exported_image']
        require(p.is_file() and p.stat().st_size > 0, f'Missing example image: {p}')
    print('8 final figures, 6 example panels and 3 diagnostic figures: OK')
    print('Figure and source-table hashes: OK')

    # Record a checksum manifest of the completed stage, excluding the report itself.
    files = sorted(p for p in BASE.rglob('*') if p.is_file()
                   and p != REPORT and p.name != REPORT.name + '.tmp')
    hashes = {p.relative_to(BASE).as_posix(): sha256(p) for p in files}
    require(sha256(DB) == db_hash, 'Database changed during audit')
    require(sha256(DOCUMENT) == doc_hash, 'Document changed during audit')
    verify_hashes(original_hashes, ROOT)
    report = {
        'stage': '04.8', 'status': 'ok',
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'database_sha256': db_hash, 'database_unchanged': True,
        'original_files_unchanged': True, 'main_evaluation_unchanged': True,
        'additional_inference': False, 'counts': counts,
        'e1_images': e1, 'pairs_by_dataset': pairs,
        'predictor_coverage': coverage, 'aggregate_metrics': aggregate,
        'total_character_errors_main_models': total_edits,
        'all_models_wrong': pattern, 'unique_correct': unique,
        'targeted_tests': len(tests), 'significant_after_holm': significant,
        'verified_prior_audits': {r: hashes[r] for r in AUDITS},
        'stage03_audit_sha256': sha256(stage03_path),
        'core_csv_counts': table_counts, 'original_file_hashes': original_hashes,
        'final_figures': len(FIGURES), 'example_panels': len(EXAMPLES),
        'brightness_figures': 3,
        'document': {'path': DOCUMENT.relative_to(ROOT).as_posix(), 'sha256': doc_hash},
        'artifact_hashes': hashes,
        'limitations': [
            'Integrity audit does not establish external validity or causal mechanisms.',
            'Hypotheses and targeted tests are partly exploratory.',
            'Unknown annotation errors and scene/training overlap remain possible.',
            'Reported visual review and prior computations were not independently rerun.',
        ],
    }
    tmp = REPORT.with_name(REPORT.name + '.tmp')
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(REPORT)
    print(f'Final audit report: {REPORT}')
    print('Database and original files unchanged: PASSED')
    print('Additional inference: NONE')
    print('STAGE 04 FINAL AUDIT PASSED')


if __name__ == '__main__':
    main()
