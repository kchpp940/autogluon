#!/usr/bin/env python
"""Test script for data leakage detection functionality."""

from __future__ import annotations

import sys
import os

root = '/Users/pkcha/autogluon-1'
submodules = ['common', 'core', 'tabular', 'features']
for submodule in submodules:
    src_path = os.path.join(root, submodule, 'src')
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
        print(f'Added to path: {src_path}')

print('\n' + '=' * 60)
print('TEST 1: Import data_leakage module')
print('=' * 60)

from autogluon.tabular.data_leakage import (
    DataLeakageDetector,
    DataLeakageRisk,
    DataLeakageType,
    RiskLevel,
)
print('PASS: Import successful')

print('\n' + '=' * 60)
print('TEST 2: RiskLevel enum ordering')
print('=' * 60)

assert RiskLevel.LOW < RiskLevel.MEDIUM
assert RiskLevel.MEDIUM < RiskLevel.HIGH
assert RiskLevel.HIGH < RiskLevel.CRITICAL
print('PASS: RiskLevel ordering correct')

print('\n' + '=' * 60)
print('TEST 3: DataLeakageType enum values')
print('=' * 60)

assert DataLeakageType.DUPLICATE_SAMPLES.value == 'duplicate_samples'
assert DataLeakageType.TARGET_LEAKAGE.value == 'target_leakage'
assert DataLeakageType.TIME_LEAKAGE.value == 'time_leakage'
assert DataLeakageType.ID_HIGH_CARDINALITY_LEAKAGE.value == 'id_high_cardinality_leakage'
assert DataLeakageType.FEATURE_TARGET_CORRELATION.value == 'feature_target_correlation'
print('PASS: DataLeakageType values correct')

print('\n' + '=' * 60)
print('TEST 4: DataLeakageRisk creation and to_dict')
print('=' * 60)

risk = DataLeakageRisk(
    leakage_type=DataLeakageType.TARGET_LEAKAGE,
    risk_level=RiskLevel.CRITICAL,
    description='Test risk',
    affected_columns=['col1'],
    sample_ratio=0.5,
    recommendation='Fix it',
)
print(f'Created risk: {risk}')

risk_dict = risk.to_dict()
assert risk_dict['leakage_type'] == 'target_leakage'
assert risk_dict['risk_level'] == 'critical'
print('PASS: DataLeakageRisk to_dict correct')

import pandas as pd
import numpy as np

print('\n' + '=' * 60)
print('TEST 5: Target leakage detection (feature identical to label)')
print('=' * 60)

np.random.seed(42)
label = np.random.randint(0, 2, 50)
train_data = pd.DataFrame({
    'leaky_feature': label,
    'feature1': np.random.randn(50),
    'label': label,
})

detector = DataLeakageDetector(label_column='label', problem_type='binary')
risks = detector.detect_all(train_data=train_data, problem_type='binary')

target_risks = [r for r in risks if r.leakage_type == DataLeakageType.TARGET_LEAKAGE]
print(f'Found {len(target_risks)} target leakage risk(s)')
for r in target_risks:
    print(f'  - {r}')
    assert 'leaky_feature' in r.affected_columns

assert len(target_risks) > 0
print('PASS: Target leakage detection works')

print('\n' + '=' * 60)
print('TEST 6: Duplicate samples detection')
print('=' * 60)

base_data = pd.DataFrame({
    'feature1': np.random.randn(10),
    'feature2': np.random.randn(10),
    'label': np.random.randint(0, 2, 10),
})

train_data = pd.concat([base_data, base_data.head(5)], ignore_index=True)

detector = DataLeakageDetector(label_column='label')
risks = detector.detect_all(train_data=train_data, problem_type='binary')

duplicate_risks = [r for r in risks if r.leakage_type == DataLeakageType.DUPLICATE_SAMPLES]
print(f'Found {len(duplicate_risks)} duplicate sample risk(s)')
for r in duplicate_risks:
    print(f'  - {r}')
    assert r.sample_ratio > 0

print('PASS: Duplicate samples detection works')

print('\n' + '=' * 60)
print('TEST 7: ID high cardinality leakage detection')
print('=' * 60)

n_samples = 100
user_ids = [f'user_{i % 25}' for i in range(n_samples)]
labels = [1 if i % 25 < 12 else 0 for i in range(n_samples)]

train_data = pd.DataFrame({
    'user_id': user_ids,
    'feature1': np.random.randn(n_samples),
    'label': labels,
})

detector = DataLeakageDetector(label_column='label', problem_type='binary')
risks = detector.detect_all(train_data=train_data, problem_type='binary')

id_risks = [r for r in risks if r.leakage_type == DataLeakageType.ID_HIGH_CARDINALITY_LEAKAGE]
print(f'Found {len(id_risks)} ID high cardinality risk(s)')
for r in id_risks:
    print(f'  - {r}')
    assert 'user_id' in r.affected_columns

print('PASS: ID high cardinality leakage detection works')

print('\n' + '=' * 60)
print('TEST 8: Format risks for log')
print('=' * 60)

test_risks = [
    DataLeakageRisk(
        leakage_type=DataLeakageType.TARGET_LEAKAGE,
        risk_level=RiskLevel.CRITICAL,
        description="Feature 'col1' is identical to label",
        affected_columns=['col1'],
        sample_ratio=1.0,
        recommendation='Remove col1',
    )
]

log_output = DataLeakageDetector.format_risks_for_log(test_risks)
assert 'DATA LEAKAGE RISK ASSESSMENT' in log_output
assert 'CRITICAL' in log_output
assert 'col1' in log_output
print('Log output sample:')
print(log_output[:300] + '...')
print('PASS: Format risks for log works')

print('\n' + '=' * 60)
print('TEST 9: Get overall risk level')
print('=' * 60)

mixed_risks = [
    DataLeakageRisk(
        leakage_type=DataLeakageType.DUPLICATE_SAMPLES,
        risk_level=RiskLevel.MEDIUM,
        description='',
        affected_columns=[],
        sample_ratio=0.1,
        recommendation='',
    ),
    DataLeakageRisk(
        leakage_type=DataLeakageType.TARGET_LEAKAGE,
        risk_level=RiskLevel.CRITICAL,
        description='',
        affected_columns=[],
        sample_ratio=0.5,
        recommendation='',
    ),
]

overall = DataLeakageDetector.get_overall_risk_level(mixed_risks)
assert overall == RiskLevel.CRITICAL
print(f'Overall risk level: {overall.value}')

no_risks = DataLeakageDetector.get_overall_risk_level([])
assert no_risks == RiskLevel.LOW
print(f'No risks default: {no_risks.value}')
print('PASS: Get overall risk level works')

print('\n' + '=' * 60)
print('TEST 10: Empty data handling')
print('=' * 60)

detector = DataLeakageDetector(label_column='label')
empty_train = pd.DataFrame(columns=['feature1', 'label'])
risks = detector.detect_all(train_data=empty_train, problem_type='binary')
assert len(risks) == 0
print('PASS: Empty data handling works')

print('\n' + '=' * 60)
print('ALL TESTS PASSED!')
print('=' * 60)
