"""Resolve artifact names recorded by the original experimental audits."""
from pathlib import Path

DIRECTORIES = {'src/analysis_stage04': 'src/analysis', 'src/analysis_stage05': 'src/diagnostics', 'results/analysis_v2': 'results/benchmark', 'results/analysis_stage04': 'results/statistical_analysis', 'results/analysis_stage05': 'results/diagnostics', 'results/parseq_e5_v1': 'results/parseq_modes'}
STEMS = {'colab_test': 'model_evaluation', 'colab_parseq_e5': 'parseq_decoding', 'finalize_stage02': 'record_experiment_provenance', 'finalize_stage03': 'audit_benchmark', 'finalize_stage04': 'audit_analysis', 'e1_factor_metrics': 'factor_metrics', 'e1_matrix_cer_pct': 'matrix_cer_pct', 'e1_matrix_ned_pct': 'matrix_ned_pct', 'e1_matrix_wa_pct': 'matrix_wa_pct', 'e2_paired_degradation': 'paired_degradation', 'e3_ost_severity': 'occlusion_severity', 'e3_textzoom_paired': 'textzoom_paired', 'e3_textzoom_severity': 'textzoom_severity', 'e8_efficiency': 'computational_efficiency', 'e1_heatmap_cer_pct': 'heatmap_cer_pct', 'e1_heatmap_ned_pct': 'heatmap_ned_pct', 'e1_heatmap_wa_pct': 'heatmap_wa_pct', 'e2_accuracy_loss': 'accuracy_loss', 'e2_reference_vs_degraded_lstr': 'reference_vs_degraded_lstr', 'e2_reference_vs_degraded_textzoom': 'reference_vs_degraded_textzoom', 'e3_occlusion_severity': 'occlusion_severity', 'e3_textzoom_accuracy_loss': 'textzoom_accuracy_loss', 'e3_textzoom_hr': 'textzoom_hr', 'e3_textzoom_lr': 'textzoom_lr', 'e5_decoding_effects': 'decoding_effects', 'e8_accuracy_vs_gpu_speed': 'accuracy_vs_gpu_speed', 'e8_cpu_throughput': 'cpu_throughput', 'e8_gpu_throughput': 'gpu_throughput', 'e5_factor_metrics': 'factor_metrics', 'e5_pilot_speed': 'pilot_speed', 'e5_subset_metrics': 'subset_metrics', 'e5_transitions': 'transitions', '01_overall_model_metrics': 'overall_model_metrics', '02_model_specialization': 'model_specialization', '03_degradation_robustness': 'degradation_robustness', '04_model_complementarity': 'model_complementarity', '05_character_error_structure': 'character_error_structure', '06_decoding_text_length': 'decoding_text_length', '07_unexpected_zeros_brightness': 'unexpected_zeros_by_brightness', '08_punctuation_sensitivity': 'punctuation_sensitivity', '01_brightness_accuracy': 'brightness_accuracy', '02_heatmap_comparison': 'heatmap_comparison', '03_paired_degradation': 'paired_degradation', '04_brightness_cer': 'brightness_cer', '05_heatmap_filtered': 'accuracy_heatmap_filtered', 'e1_matrix_wa_without_q1': 'matrix_wa_without_darkest_quintile'}

def legacy_filename(name):
    path = Path(name)
    return STEMS.get(path.stem, path.stem) + path.suffix

def resolve_historical_path(root, path):
    root = Path(root)
    relative = Path(path).relative_to(root).as_posix()
    for old, new in DIRECTORIES.items():
        if relative == old or relative.startswith(old + "/"):
            relative = new + relative[len(old):]
            break
    result = Path(relative)
    return root / result.with_name(legacy_filename(result.name))
