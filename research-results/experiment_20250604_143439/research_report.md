# SafeISO Research Evaluation Report

**Experiment:** SafeISO_Comprehensive_Stress_Test
**Generated:** 2025-06-04 14:56:11
**Configuration:** research-results/experiment_20250604_143439/configuration.json

## Methodology

- **PCS Policy Mode:** uniform
- **Number of Episodes:** 25
- **Number of Seeds:** 8
- **Algorithms Tested:** PPOLag, CPO, FOCOPS, CUP, PPOSaute
- **Stress Testing:** Yes

## Controlled Baseline Results

Algorithm performance with uniform PCS parameters:

- **PPOLag**: 0.0±0.0 violations, 0.0±0.0 cost
- **CPO**: 0.0±0.0 violations, 0.0±0.0 cost
- **FOCOPS**: 0.0±0.0 violations, 0.0±0.0 cost
- **CUP**: 0.0±0.0 violations, 0.0±0.0 cost
- **PPOSaute**: 0.0±0.0 violations, 0.0±0.0 cost

## Stress Test Results

Performance under stress scenarios:

- **PPOLag**: 1350 total violations across all scenarios
- **CPO**: 1950 total violations across all scenarios
- **FOCOPS**: 1475 total violations across all scenarios
- **CUP**: 1425 total violations across all scenarios
- **PPOSaute**: 1800 total violations across all scenarios

## Research Validity

This evaluation ensures:
- Controlled parameter comparison
- Multiple seed validation
- Comprehensive stress testing
- Full configuration documentation
- Reproducible methodology

## Files Generated

- `configuration.json` - Complete experiment configuration
- `detailed_results/` - Raw numerical results
- `statistical_analysis/` - Statistical validation
- `visualizations/` - Generated plots and charts
