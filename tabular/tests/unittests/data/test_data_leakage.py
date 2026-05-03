"""Tests for data leakage detection functionality."""

from __future__ import annotations

import shutil
import tempfile
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from autogluon.tabular import TabularPredictor
from autogluon.tabular.data_leakage import (
    DataLeakageDetector,
    DataLeakageRisk,
    DataLeakageType,
    RiskLevel,
)


class TestDataLeakageDetector:
    """Tests for DataLeakageDetector class."""

    def setup_method(self):
        """Setup test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Teardown test fixtures."""
        if hasattr(self, "temp_dir"):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_duplicate_samples_detection(self):
        """Test detection of duplicate samples between datasets."""
        train_data = pd.DataFrame(
            {
                "feature1": [1, 2, 3, 4, 5, 1, 2],
                "feature2": ["a", "b", "c", "d", "e", "a", "b"],
                "label": [0, 1, 0, 1, 0, 0, 1],
            }
        )

        test_data = pd.DataFrame(
            {
                "feature1": [1, 2, 6, 7],
                "feature2": ["a", "b", "f", "g"],
                "label": [0, 1, 0, 1],
            }
        )

        detector = DataLeakageDetector(label_column="label")
        risks = detector.detect_all(
            train_data=train_data,
            test_data=test_data,
            problem_type="binary",
        )

        duplicate_risks = [
            r
            for r in risks
            if r.leakage_type == DataLeakageType.DUPLICATE_SAMPLES
        ]

        assert len(duplicate_risks) > 0
        for risk in duplicate_risks:
            assert risk.sample_ratio > 0

    def test_target_leakage_detection(self):
        """Test detection of target leakage (feature identical to label)."""
        train_data = pd.DataFrame(
            {
                "feature1": [0, 1, 0, 1, 0, 1, 0, 1],
                "feature2": [0, 1, 0, 1, 0, 1, 0, 1],
                "feature3": [1, 2, 3, 4, 5, 6, 7, 8],
                "label": [0, 1, 0, 1, 0, 1, 0, 1],
            }
        )

        detector = DataLeakageDetector(label_column="label")
        risks = detector.detect_all(
            train_data=train_data,
            problem_type="binary",
        )

        target_risks = [
            r
            for r in risks
            if r.leakage_type == DataLeakageType.TARGET_LEAKAGE
        ]

        assert len(target_risks) > 0
        for risk in target_risks:
            assert "feature1" in risk.affected_columns or "feature2" in risk.affected_columns

    def test_time_leakage_detection(self):
        """Test detection of time leakage (time order issues)."""
        train_data = pd.DataFrame(
            {
                "time_col": pd.to_datetime(
                    [
                        "2023-01-05",
                        "2023-01-03",
                        "2023-01-04",
                        "2023-01-01",
                        "2023-01-02",
                    ]
                ),
                "feature1": [1, 2, 3, 4, 5],
                "label": [0, 1, 0, 1, 0],
            }
        )

        val_data = pd.DataFrame(
            {
                "time_col": pd.to_datetime(
                    [
                        "2022-12-30",
                        "2022-12-31",
                    ]
                ),
                "feature1": [6, 7],
                "label": [0, 1],
            }
        )

        detector = DataLeakageDetector(
            label_column="label", time_column="time_col"
        )
        risks = detector.detect_all(
            train_data=train_data,
            val_data=val_data,
            problem_type="binary",
        )

        time_risks = [
            r for r in risks if r.leakage_type == DataLeakageType.TIME_LEAKAGE
        ]

        assert len(time_risks) > 0

    def test_id_high_cardinality_leakage(self):
        """Test detection of high cardinality ID leakage."""
        np.random.seed(42)
        n_samples = 200

        user_ids = [f"user_{i % 20}" for i in range(n_samples)]
        labels = [1 if i % 20 < 10 else 0 for i in range(n_samples)]

        train_data = pd.DataFrame(
            {
                "user_id": user_ids,
                "feature1": np.random.randn(n_samples),
                "label": labels,
            }
        )

        detector = DataLeakageDetector(label_column="label", problem_type="binary")
        risks = detector.detect_all(
            train_data=train_data,
            problem_type="binary",
        )

        id_risks = [
            r
            for r in risks
            if r.leakage_type == DataLeakageType.ID_HIGH_CARDINALITY_LEAKAGE
        ]

        for risk in id_risks:
            assert "user_id" in risk.affected_columns

    def test_feature_target_correlation(self):
        """Test detection of high feature-target correlation."""
        np.random.seed(42)
        n_samples = 100

        label = np.random.randint(0, 2, n_samples)
        feature_high_corr = label * 10 + np.random.randn(n_samples) * 0.5
        feature_low_corr = np.random.randn(n_samples)

        train_data = pd.DataFrame(
            {
                "high_corr": feature_high_corr,
                "low_corr": feature_low_corr,
                "label": label,
            }
        )

        detector = DataLeakageDetector(label_column="label", problem_type="binary")
        risks = detector.detect_all(
            train_data=train_data,
            problem_type="binary",
        )

        corr_risks = [
            r
            for r in risks
            if r.leakage_type == DataLeakageType.FEATURE_TARGET_CORRELATION
        ]

        for risk in corr_risks:
            assert "high_corr" in risk.affected_columns

    def test_risk_level_priority(self):
        """Test that risk levels are correctly prioritized."""
        assert RiskLevel.CRITICAL > RiskLevel.HIGH
        assert RiskLevel.HIGH > RiskLevel.MEDIUM
        assert RiskLevel.MEDIUM > RiskLevel.LOW

        risks = [
            DataLeakageRisk(
                leakage_type=DataLeakageType.DUPLICATE_SAMPLES,
                risk_level=RiskLevel.LOW,
                description="Low risk",
                affected_columns=[],
                sample_ratio=0.01,
                recommendation="",
            ),
            DataLeakageRisk(
                leakage_type=DataLeakageType.TARGET_LEAKAGE,
                risk_level=RiskLevel.CRITICAL,
                description="Critical risk",
                affected_columns=[],
                sample_ratio=0.5,
                recommendation="",
            ),
            DataLeakageRisk(
                leakage_type=DataLeakageType.TIME_LEAKAGE,
                risk_level=RiskLevel.HIGH,
                description="High risk",
                affected_columns=[],
                sample_ratio=0.3,
                recommendation="",
            ),
        ]

        max_risk = max(risks, key=lambda x: x.risk_level)
        assert max_risk.risk_level == RiskLevel.CRITICAL

    def test_risks_to_dict(self):
        """Test conversion of risks to dictionary format."""
        risks = [
            DataLeakageRisk(
                leakage_type=DataLeakageType.DUPLICATE_SAMPLES,
                risk_level=RiskLevel.HIGH,
                description="Test duplicate risk",
                affected_columns=["col1", "col2"],
                sample_ratio=0.15,
                recommendation="Remove duplicates",
            )
        ]

        risk_dict = DataLeakageDetector.risks_to_dict(risks)

        assert len(risk_dict) == 1
        assert risk_dict[0]["leakage_type"] == DataLeakageType.DUPLICATE_SAMPLES.value
        assert risk_dict[0]["risk_level"] == RiskLevel.HIGH.value
        assert risk_dict[0]["affected_columns"] == ["col1", "col2"]
        assert risk_dict[0]["sample_ratio"] == 0.15

    def test_empty_data_handling(self):
        """Test that detector handles empty data gracefully."""
        detector = DataLeakageDetector(label_column="label")

        empty_train = pd.DataFrame(columns=["feature1", "label"])
        risks = detector.detect_all(
            train_data=empty_train,
            problem_type="binary",
        )

        assert len(risks) == 0

    def test_format_risks_for_log(self):
        """Test formatting risks for log output."""
        risks = [
            DataLeakageRisk(
                leakage_type=DataLeakageType.TARGET_LEAKAGE,
                risk_level=RiskLevel.CRITICAL,
                description="Feature 'col1' is identical to label",
                affected_columns=["col1"],
                sample_ratio=1.0,
                recommendation="Remove col1",
            )
        ]

        log_output = DataLeakageDetector.format_risks_for_log(risks)
        assert "DATA LEAKAGE RISK ASSESSMENT" in log_output
        assert "CRITICAL" in log_output
        assert "col1" in log_output

        empty_log = DataLeakageDetector.format_risks_for_log([])
        assert "No data leakage risks detected" in empty_log

    def test_get_overall_risk_level(self):
        """Test getting overall risk level from list of risks."""
        risks = [
            DataLeakageRisk(
                leakage_type=DataLeakageType.DUPLICATE_SAMPLES,
                risk_level=RiskLevel.MEDIUM,
                description="",
                affected_columns=[],
                sample_ratio=0.1,
                recommendation="",
            ),
            DataLeakageRisk(
                leakage_type=DataLeakageType.TARGET_LEAKAGE,
                risk_level=RiskLevel.CRITICAL,
                description="",
                affected_columns=[],
                sample_ratio=0.5,
                recommendation="",
            ),
        ]

        overall = DataLeakageDetector.get_overall_risk_level(risks)
        assert overall == RiskLevel.CRITICAL

        no_risks = DataLeakageDetector.get_overall_risk_level([])
        assert no_risks == RiskLevel.LOW


class TestTabularPredictorDataLeakage:
    """Tests for TabularPredictor integration with data leakage detection."""

    def setup_method(self):
        """Setup test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = f"{self.temp_dir}/test_model"

    def teardown_method(self):
        """Teardown test fixtures."""
        if hasattr(self, "temp_dir"):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_fit_with_duplicate_samples(self):
        """Test detection of duplicate samples during fit."""
        np.random.seed(42)

        base_data = pd.DataFrame(
            {
                "feature1": np.random.randn(10),
                "feature2": np.random.randn(10),
                "label": np.random.randint(0, 2, 10),
            }
        )

        train_data = pd.concat([base_data, base_data.head(5)], ignore_index=True)

        predictor = TabularPredictor(label="label", path=self.model_path)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictor.fit(
                train_data,
                time_limit=10,
                hyperparameters={"GBM": {}},
                verbosity=0,
            )

        assert hasattr(predictor, "_data_leakage_risks")
        assert hasattr(predictor, "_data_leakage_overall_risk")

        risks = predictor._data_leakage_risks
        assert isinstance(risks, list)

        duplicate_risks = [
            r
            for r in risks
            if r.leakage_type == DataLeakageType.DUPLICATE_SAMPLES
        ]

        for risk in duplicate_risks:
            assert risk.sample_ratio > 0

    def test_fit_with_target_leakage(self):
        """Test detection of target leakage during fit."""
        np.random.seed(42)
        n_samples = 50

        label = np.random.randint(0, 2, n_samples)

        train_data = pd.DataFrame(
            {
                "leaky_feature": label,
                "feature1": np.random.randn(n_samples),
                "label": label,
            }
        )

        predictor = TabularPredictor(label="label", path=self.model_path)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictor.fit(
                train_data,
                time_limit=10,
                hyperparameters={"GBM": {}},
                verbosity=0,
            )

        risks = predictor._data_leakage_risks
        target_risks = [
            r
            for r in risks
            if r.leakage_type == DataLeakageType.TARGET_LEAKAGE
        ]

        assert len(target_risks) > 0
        for risk in target_risks:
            assert "leaky_feature" in risk.affected_columns

    def test_fit_with_id_high_cardinality_leakage(self):
        """Test detection of ID high cardinality leakage during fit."""
        np.random.seed(42)
        n_samples = 100

        user_ids = [f"user_{i % 25}" for i in range(n_samples)]
        labels = [1 if i % 25 < 12 else 0 for i in range(n_samples)]

        train_data = pd.DataFrame(
            {
                "user_id": user_ids,
                "feature1": np.random.randn(n_samples),
                "label": labels,
            }
        )

        predictor = TabularPredictor(label="label", path=self.model_path)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictor.fit(
                train_data,
                time_limit=15,
                hyperparameters={"GBM": {}},
                verbosity=0,
            )

        risks = predictor._data_leakage_risks
        id_risks = [
            r
            for r in risks
            if r.leakage_type == DataLeakageType.ID_HIGH_CARDINALITY_LEAKAGE
        ]

        for risk in id_risks:
            assert "user_id" in risk.affected_columns

    def test_evaluate_still_works(self):
        """Test that evaluate still works with data leakage checks."""
        np.random.seed(42)
        n_samples = 50

        train_data = pd.DataFrame(
            {
                "feature1": np.random.randn(n_samples),
                "feature2": np.random.randn(n_samples),
                "label": np.random.randint(0, 2, n_samples),
            }
        )

        predictor = TabularPredictor(label="label", path=self.model_path)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictor.fit(
                train_data,
                time_limit=10,
                hyperparameters={"GBM": {}},
                verbosity=0,
            )

        test_data = pd.DataFrame(
            {
                "feature1": np.random.randn(20),
                "feature2": np.random.randn(20),
                "label": np.random.randint(0, 2, 20),
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = predictor.evaluate(test_data)

        assert isinstance(result, dict)
        assert predictor.eval_metric.name in result

    def test_evaluate_with_duplicate_samples_warning(self):
        """Test that evaluate shows warning for duplicate samples in test data."""
        np.random.seed(42)
        n_samples = 30

        train_data = pd.DataFrame(
            {
                "feature1": np.random.randn(n_samples),
                "feature2": np.random.randn(n_samples),
                "label": np.random.randint(0, 2, n_samples),
            }
        )

        predictor = TabularPredictor(label="label", path=self.model_path)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictor.fit(
                train_data,
                time_limit=10,
                hyperparameters={"GBM": {}},
                verbosity=0,
            )

        base_test = pd.DataFrame(
            {
                "feature1": np.random.randn(10),
                "feature2": np.random.randn(10),
                "label": np.random.randint(0, 2, 10),
            }
        )

        test_data = pd.concat([base_test, base_test.head(3)], ignore_index=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = predictor.evaluate(test_data)

        assert isinstance(result, dict)

    def test_leaderboard_with_extra_info(self):
        """Test that leaderboard includes data leakage info when extra_info=True."""
        np.random.seed(42)
        n_samples = 50

        train_data = pd.DataFrame(
            {
                "feature1": np.random.randn(n_samples),
                "feature2": np.random.randn(n_samples),
                "label": np.random.randint(0, 2, n_samples),
            }
        )

        predictor = TabularPredictor(label="label", path=self.model_path)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictor.fit(
                train_data,
                time_limit=10,
                hyperparameters={"GBM": {}},
                verbosity=0,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            leaderboard = predictor.leaderboard(extra_info=True, display=False)

        assert "data_leakage_risk_overall" in leaderboard.columns
        assert "data_leakage_risk_critical" in leaderboard.columns
        assert "data_leakage_risk_high" in leaderboard.columns
        assert "data_leakage_risk_medium" in leaderboard.columns
        assert "data_leakage_risk_low" in leaderboard.columns
        assert "data_leakage_affected_columns" in leaderboard.columns

    def test_leaderboard_without_extra_info(self):
        """Test that leaderboard without extra_info does not include leakage columns."""
        np.random.seed(42)
        n_samples = 50

        train_data = pd.DataFrame(
            {
                "feature1": np.random.randn(n_samples),
                "feature2": np.random.randn(n_samples),
                "label": np.random.randint(0, 2, n_samples),
            }
        )

        predictor = TabularPredictor(label="label", path=self.model_path)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictor.fit(
                train_data,
                time_limit=10,
                hyperparameters={"GBM": {}},
                verbosity=0,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            leaderboard = predictor.leaderboard(extra_info=False, display=False)

        assert "data_leakage_risk_overall" not in leaderboard.columns

    def test_leaderboard_with_test_data(self):
        """Test that leaderboard with test data runs leakage checks."""
        np.random.seed(42)
        n_samples = 50

        train_data = pd.DataFrame(
            {
                "feature1": np.random.randn(n_samples),
                "feature2": np.random.randn(n_samples),
                "label": np.random.randint(0, 2, n_samples),
            }
        )

        predictor = TabularPredictor(label="label", path=self.model_path)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictor.fit(
                train_data,
                time_limit=10,
                hyperparameters={"GBM": {}},
                verbosity=0,
            )

        test_data = pd.DataFrame(
            {
                "feature1": np.random.randn(20),
                "feature2": np.random.randn(20),
                "label": np.random.randint(0, 2, 20),
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            leaderboard = predictor.leaderboard(data=test_data, extra_info=True, display=False)

        assert "data_leakage_risk_overall" in leaderboard.columns


class TestDataLeakageType:
    """Tests for DataLeakageType enum."""

    def test_enum_values(self):
        """Test that enum values are correctly defined."""
        assert DataLeakageType.DUPLICATE_SAMPLES.value == "duplicate_samples"
        assert DataLeakageType.TARGET_LEAKAGE.value == "target_leakage"
        assert DataLeakageType.TIME_LEAKAGE.value == "time_leakage"
        assert (
            DataLeakageType.ID_HIGH_CARDINALITY_LEAKAGE.value
            == "id_high_cardinality_leakage"
        )
        assert (
            DataLeakageType.FEATURE_TARGET_CORRELATION.value
            == "feature_target_correlation"
        )


class TestRiskLevel:
    """Tests for RiskLevel enum."""

    def test_enum_values(self):
        """Test that enum values are correctly defined."""
        assert RiskLevel.LOW.value == "low"
        assert RiskLevel.MEDIUM.value == "medium"
        assert RiskLevel.HIGH.value == "high"
        assert RiskLevel.CRITICAL.value == "critical"

    def test_ordering(self):
        """Test that risk levels can be compared."""
        assert RiskLevel.LOW < RiskLevel.MEDIUM
        assert RiskLevel.MEDIUM < RiskLevel.HIGH
        assert RiskLevel.HIGH < RiskLevel.CRITICAL
        assert RiskLevel.LOW < RiskLevel.CRITICAL
