from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import pearsonr, spearmanr

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DataLeakageType(Enum):
    DUPLICATE_SAMPLES = "duplicate_samples"
    TARGET_LEAKAGE = "target_leakage"
    TIME_LEAKAGE = "time_leakage"
    ID_HIGH_CARDINALITY_LEAKAGE = "id_high_cardinality_leakage"
    FEATURE_TARGET_CORRELATION = "feature_target_correlation"


@dataclass
class DataLeakageRisk:
    leakage_type: DataLeakageType
    risk_level: RiskLevel
    affected_columns: List[str]
    sample_ratio: float
    description: str
    recommendation: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "leakage_type": self.leakage_type.value,
            "risk_level": self.risk_level.value,
            "affected_columns": self.affected_columns,
            "sample_ratio": self.sample_ratio,
            "description": self.description,
            "recommendation": self.recommendation,
            "details": self.details,
        }

    def __str__(self) -> str:
        return (
            f"[{self.risk_level.value.upper()}] {self.leakage_type.value}: "
            f"{self.description} (affected: {self.affected_columns}, ratio: {self.sample_ratio:.2%})"
        )


class DataLeakageDetector:
    def __init__(
        self,
        label_column: str,
        problem_type: Optional[str] = None,
        sample_weight_column: Optional[str] = None,
        groups_column: Optional[str] = None,
        time_column: Optional[str] = None,
        high_cardinality_threshold: int = 50,
        correlation_threshold: float = 0.95,
        duplicate_ratio_threshold: float = 0.01,
    ):
        self.label_column = label_column
        self.problem_type = problem_type
        self.sample_weight_column = sample_weight_column
        self.groups_column = groups_column
        self.time_column = time_column
        self.high_cardinality_threshold = high_cardinality_threshold
        self.correlation_threshold = correlation_threshold
        self.duplicate_ratio_threshold = duplicate_ratio_threshold

    def detect_all(
        self,
        train_data: pd.DataFrame,
        val_data: Optional[pd.DataFrame] = None,
        test_data: Optional[pd.DataFrame] = None,
    ) -> List[DataLeakageRisk]:
        risks: List[DataLeakageRisk] = []

        risks.extend(self._detect_duplicate_samples(train_data, val_data, test_data))

        risks.extend(self._detect_target_leakage(train_data, val_data, test_data))

        if self.time_column is not None or self._detect_potential_time_columns(train_data):
            risks.extend(self._detect_time_leakage(train_data, val_data, test_data))

        risks.extend(self._detect_id_high_cardinality_leakage(train_data))

        risks.extend(self._detect_feature_target_correlation(train_data))

        risks = sorted(risks, key=lambda x: self._risk_level_priority(x.risk_level), reverse=True)

        return risks

    def _risk_level_priority(self, risk_level: RiskLevel) -> int:
        priority = {
            RiskLevel.CRITICAL: 4,
            RiskLevel.HIGH: 3,
            RiskLevel.MEDIUM: 2,
            RiskLevel.LOW: 1,
        }
        return priority.get(risk_level, 0)

    def _detect_duplicate_samples(
        self,
        train_data: pd.DataFrame,
        val_data: Optional[pd.DataFrame] = None,
        test_data: Optional[pd.DataFrame] = None,
    ) -> List[DataLeakageRisk]:
        risks: List[DataLeakageRisk] = []
        feature_columns = [
            col
            for col in train_data.columns
            if col
            not in [
                self.label_column,
                self.sample_weight_column,
                self.groups_column,
            ]
            if col is not None
        ]

        train_duplicates = train_data.duplicated(subset=feature_columns, keep=False)
        train_duplicate_count = train_duplicates.sum()
        train_duplicate_ratio = train_duplicate_count / len(train_data) if len(train_data) > 0 else 0

        if train_duplicate_ratio > self.duplicate_ratio_threshold:
            risk_level = self._get_risk_level_from_ratio(train_duplicate_ratio)
            risks.append(
                DataLeakageRisk(
                    leakage_type=DataLeakageType.DUPLICATE_SAMPLES,
                    risk_level=risk_level,
                    affected_columns=feature_columns,
                    sample_ratio=train_duplicate_ratio,
                    description=f"Found {train_duplicate_count} duplicate samples in training data ({train_duplicate_ratio:.2%})",
                    recommendation=(
                        "Consider removing duplicate samples from training data. "
                        "Duplicates can cause overfitting and inflated validation scores."
                    ),
                    details={
                        "train_duplicate_count": int(train_duplicate_count),
                        "train_duplicate_indices": train_data[train_duplicates].index.tolist()[:100],
                    },
                )
            )

        if val_data is not None:
            train_hash = train_data[feature_columns].apply(tuple, axis=1)
            val_hash = val_data[feature_columns].apply(tuple, axis=1)

            train_val_overlap = val_hash.isin(train_hash)
            train_val_overlap_count = train_val_overlap.sum()
            train_val_overlap_ratio = train_val_overlap_count / len(val_data) if len(val_data) > 0 else 0

            if train_val_overlap_ratio > self.duplicate_ratio_threshold:
                risk_level = self._get_risk_level_from_ratio(train_val_overlap_ratio)
                risks.append(
                    DataLeakageRisk(
                        leakage_type=DataLeakageType.DUPLICATE_SAMPLES,
                        risk_level=risk_level,
                        affected_columns=feature_columns,
                        sample_ratio=train_val_overlap_ratio,
                        description=(
                            f"Found {train_val_overlap_count} samples in validation data that also exist in training data "
                            f"({train_val_overlap_ratio:.2%} of validation data)"
                        ),
                        recommendation=(
                            "Remove overlapping samples between training and validation data. "
                            "This is a critical data leakage issue that will produce misleading validation scores."
                        ),
                        details={
                            "train_val_overlap_count": int(train_val_overlap_count),
                            "overlap_ratio_val": train_val_overlap_ratio,
                        },
                    )
                )

        if test_data is not None:
            train_hash = train_data[feature_columns].apply(tuple, axis=1)
            test_hash = test_data[feature_columns].apply(tuple, axis=1)

            train_test_overlap = test_hash.isin(train_hash)
            train_test_overlap_count = train_test_overlap.sum()
            train_test_overlap_ratio = train_test_overlap_count / len(test_data) if len(test_data) > 0 else 0

            if train_test_overlap_ratio > self.duplicate_ratio_threshold:
                risk_level = self._get_risk_level_from_ratio(train_test_overlap_ratio)
                risks.append(
                    DataLeakageRisk(
                        leakage_type=DataLeakageType.DUPLICATE_SAMPLES,
                        risk_level=risk_level,
                        affected_columns=feature_columns,
                        sample_ratio=train_test_overlap_ratio,
                        description=(
                            f"Found {train_test_overlap_count} samples in test data that also exist in training data "
                            f"({train_test_overlap_ratio:.2%} of test data)"
                        ),
                        recommendation=(
                            "This indicates a serious data leakage issue. Test data should never overlap with training data. "
                            "Ensure proper data splitting and that test data is truly unseen."
                        ),
                        details={
                            "train_test_overlap_count": int(train_test_overlap_count),
                            "overlap_ratio_test": train_test_overlap_ratio,
                        },
                    )
                )

            if val_data is not None:
                val_hash = val_data[feature_columns].apply(tuple, axis=1)
                val_test_overlap = test_hash.isin(val_hash)
                val_test_overlap_count = val_test_overlap.sum()
                val_test_overlap_ratio = val_test_overlap_count / len(test_data) if len(test_data) > 0 else 0

                if val_test_overlap_ratio > self.duplicate_ratio_threshold:
                    risk_level = self._get_risk_level_from_ratio(val_test_overlap_ratio)
                    risks.append(
                        DataLeakageRisk(
                            leakage_type=DataLeakageType.DUPLICATE_SAMPLES,
                            risk_level=risk_level,
                            affected_columns=feature_columns,
                            sample_ratio=val_test_overlap_ratio,
                            description=(
                                f"Found {val_test_overlap_count} samples in test data that also exist in validation data "
                                f"({val_test_overlap_ratio:.2%} of test data)"
                            ),
                            recommendation=(
                                "Test data should not overlap with validation data. "
                                "This may indicate improper data splitting or data leakage."
                            ),
                            details={
                                "val_test_overlap_count": int(val_test_overlap_count),
                                "overlap_ratio_test_val": val_test_overlap_ratio,
                            },
                        )
                    )

        return risks

    def _detect_target_leakage(
        self,
        train_data: pd.DataFrame,
        val_data: Optional[pd.DataFrame] = None,
        test_data: Optional[pd.DataFrame] = None,
    ) -> List[DataLeakageRisk]:
        risks: List[DataLeakageRisk] = []

        feature_columns = [
            col
            for col in train_data.columns
            if col
            not in [
                self.label_column,
                self.sample_weight_column,
                self.groups_column,
            ]
            if col is not None
        ]

        for col in feature_columns:
            if col == self.label_column:
                continue

            train_col = train_data[col]
            train_label = train_data[self.label_column]

            if train_col.dtype == train_label.dtype:
                if train_col.equals(train_label):
                    risks.append(
                        DataLeakageRisk(
                            leakage_type=DataLeakageType.TARGET_LEAKAGE,
                            risk_level=RiskLevel.CRITICAL,
                            affected_columns=[col],
                            sample_ratio=1.0,
                            description=f"Feature column '{col}' is identical to the label column",
                            recommendation=(
                                f"Remove column '{col}' from your data immediately. "
                                "This is the target variable itself and using it as a feature constitutes direct target leakage."
                            ),
                            details={
                                "column": col,
                                "is_identical": True,
                            },
                        )
                    )
                    continue

            train_col_notna = train_col.notna()
            train_label_notna = train_label.notna()
            valid_mask = train_col_notna & train_label_notna

            if valid_mask.sum() > 0:
                train_col_valid = train_col[valid_mask]
                train_label_valid = train_label[valid_mask]

                if pd.api.types.is_numeric_dtype(train_col_valid) and pd.api.types.is_numeric_dtype(
                    train_label_valid
                ):
                    try:
                        correlation, p_value = pearsonr(train_col_valid, train_label_valid)
                        abs_correlation = abs(correlation)

                        if abs_correlation > self.correlation_threshold:
                            risk_level = (
                                RiskLevel.CRITICAL if abs_correlation > 0.99 else RiskLevel.HIGH
                            )
                            risks.append(
                                DataLeakageRisk(
                                    leakage_type=DataLeakageType.TARGET_LEAKAGE,
                                    risk_level=risk_level,
                                    affected_columns=[col],
                                    sample_ratio=1.0,
                                    description=(
                                        f"Feature column '{col}' has extremely high correlation with label "
                                        f"(r={correlation:.4f}, p={p_value:.4e})"
                                    ),
                                    recommendation=(
                                        f"Investigate column '{col}' carefully. "
                                        f"A correlation of {correlation:.4f} with the target suggests potential target leakage. "
                                        "Verify if this feature would be available at prediction time."
                                    ),
                                    details={
                                        "column": col,
                                        "correlation": float(correlation),
                                        "p_value": float(p_value),
                                        "correlation_method": "pearson",
                                    },
                                )
                            )
                    except (ValueError, TypeError):
                        pass
                elif pd.api.types.is_categorical_dtype(
                    train_col_valid
                ) or train_col_valid.dtype == object:
                    try:
                        contingency_table = pd.crosstab(train_col_valid, train_label_valid)
                        if len(contingency_table) > 1 and len(contingency_table.columns) > 1:
                            chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
                            n = contingency_table.sum().sum()
                            phi2 = chi2 / n
                            r, k = contingency_table.shape
                            cramers_v = np.sqrt(phi2 / min(k - 1, r - 1))

                            if cramers_v > self.correlation_threshold:
                                risk_level = (
                                    RiskLevel.CRITICAL if cramers_v > 0.99 else RiskLevel.HIGH
                                )
                                risks.append(
                                    DataLeakageRisk(
                                        leakage_type=DataLeakageType.TARGET_LEAKAGE,
                                        risk_level=risk_level,
                                        affected_columns=[col],
                                        sample_ratio=1.0,
                                        description=(
                                            f"Categorical feature column '{col}' has extremely high association with label "
                                            f"(Cramer's V={cramers_v:.4f}, chi2={chi2:.4f}, p={p_value:.4e})"
                                        ),
                                        recommendation=(
                                            f"Investigate column '{col}' carefully. "
                                            f"A Cramer's V of {cramers_v:.4f} with the target suggests potential target leakage. "
                                            "Verify if this feature would be available at prediction time, especially if it's derived from the target."
                                        ),
                                        details={
                                            "column": col,
                                            "cramers_v": float(cramers_v),
                                            "chi2": float(chi2),
                                            "p_value": float(p_value),
                                            "association_method": "cramers_v",
                                        },
                                    )
                                )
                    except (ValueError, TypeError):
                        pass

        return risks

    def _detect_potential_time_columns(self, data: pd.DataFrame) -> List[str]:
        time_columns = []
        for col in data.columns:
            if col in [self.label_column, self.sample_weight_column, self.groups_column]:
                continue

            if pd.api.types.is_datetime64_any_dtype(data[col]):
                time_columns.append(col)
            elif "time" in col.lower() or "date" in col.lower() or "timestamp" in col.lower():
                try:
                    pd.to_datetime(data[col], errors="raise")
                    time_columns.append(col)
                except (ValueError, TypeError):
                    pass

        return time_columns

    def _detect_time_leakage(
        self,
        train_data: pd.DataFrame,
        val_data: Optional[pd.DataFrame] = None,
        test_data: Optional[pd.DataFrame] = None,
    ) -> List[DataLeakageRisk]:
        risks: List[DataLeakageRisk] = []

        time_columns = []
        if self.time_column is not None and self.time_column in train_data.columns:
            time_columns = [self.time_column]
        else:
            time_columns = self._detect_potential_time_columns(train_data)

        if not time_columns:
            return risks

        for time_col in time_columns:
            try:
                train_time = pd.to_datetime(train_data[time_col])

                train_diff = train_time.sort_values().diff()
                negative_gaps = (train_diff < pd.Timedelta(0)).sum()
                if negative_gaps > 0:
                    negative_ratio = negative_gaps / len(train_time)
                    risk_level = self._get_risk_level_from_ratio(negative_ratio)
                    risks.append(
                        DataLeakageRisk(
                            leakage_type=DataLeakageType.TIME_LEAKAGE,
                            risk_level=risk_level,
                            affected_columns=[time_col],
                            sample_ratio=negative_ratio,
                            description=(
                                f"Time column '{time_col}' has {negative_gaps} out-of-order timestamps "
                                f"({negative_ratio:.2%} of transitions)"
                            ),
                            recommendation=(
                                "Ensure data is sorted by time before splitting. "
                                "Out-of-order timestamps can lead to future information leakage in time-series scenarios. "
                                "Consider using time-based train/validation/test splits instead of random splits."
                            ),
                            details={
                                "time_column": time_col,
                                "negative_gap_count": int(negative_gaps),
                                "negative_gap_ratio": negative_ratio,
                            },
                        )
                    )

                if val_data is not None and time_col in val_data.columns:
                    try:
                        val_time = pd.to_datetime(val_data[time_col])
                        train_max_time = train_time.max()
                        val_min_time = val_time.min()

                        if val_min_time <= train_max_time:
                            overlap_count = (val_time <= train_max_time).sum()
                            overlap_ratio = overlap_count / len(val_time)
                            risk_level = (
                                RiskLevel.CRITICAL if overlap_ratio > 0.5 else RiskLevel.HIGH
                            )
                            risks.append(
                                DataLeakageRisk(
                                    leakage_type=DataLeakageType.TIME_LEAKAGE,
                                    risk_level=risk_level,
                                    affected_columns=[time_col],
                                    sample_ratio=overlap_ratio,
                                    description=(
                                        f"Validation data contains {overlap_count} samples with timestamps earlier than or equal to "
                                        f"the latest training timestamp. "
                                        f"Train max: {train_max_time}, Val min: {val_min_time}"
                                    ),
                                    recommendation=(
                                        "This is a critical time leakage issue! Validation data should not contain samples "
                                        "from before or during the training time period. "
                                        "Use time-based splitting: train on earlier data, validate on later data."
                                    ),
                                    details={
                                        "time_column": time_col,
                                        "train_max_time": str(train_max_time),
                                        "val_min_time": str(val_min_time),
                                        "val_overlap_count": int(overlap_count),
                                        "val_overlap_ratio": overlap_ratio,
                                    },
                                )
                            )
                    except (ValueError, TypeError):
                        pass

                if test_data is not None and time_col in test_data.columns:
                    try:
                        test_time = pd.to_datetime(test_data[time_col])
                        train_max_time = train_time.max()
                        test_min_time = test_time.min()

                        if test_min_time <= train_max_time:
                            overlap_count = (test_time <= train_max_time).sum()
                            overlap_ratio = overlap_count / len(test_time)
                            risk_level = (
                                RiskLevel.CRITICAL if overlap_ratio > 0.5 else RiskLevel.HIGH
                            )
                            risks.append(
                                DataLeakageRisk(
                                    leakage_type=DataLeakageType.TIME_LEAKAGE,
                                    risk_level=risk_level,
                                    affected_columns=[time_col],
                                    sample_ratio=overlap_ratio,
                                    description=(
                                        f"Test data contains {overlap_count} samples with timestamps earlier than or equal to "
                                        f"the latest training timestamp. "
                                        f"Train max: {train_max_time}, Test min: {test_min_time}"
                                    ),
                                    recommendation=(
                                        "This indicates potential time leakage! Test data should ideally be from a later "
                                        "time period than training data to simulate real-world deployment. "
                                        "If this is intentional, ensure your validation strategy properly mimics this scenario."
                                    ),
                                    details={
                                        "time_column": time_col,
                                        "train_max_time": str(train_max_time),
                                        "test_min_time": str(test_min_time),
                                        "test_overlap_count": int(overlap_count),
                                        "test_overlap_ratio": overlap_ratio,
                                    },
                                )
                            )
                    except (ValueError, TypeError):
                        pass

            except (ValueError, TypeError):
                continue

        return risks

    def _detect_id_high_cardinality_leakage(self, train_data: pd.DataFrame) -> List[DataLeakageRisk]:
        risks: List[DataLeakageRisk] = []

        feature_columns = [
            col
            for col in train_data.columns
            if col
            not in [
                self.label_column,
                self.sample_weight_column,
                self.groups_column,
            ]
            if col is not None
        ]

        for col in feature_columns:
            train_col = train_data[col]
            n_unique = train_col.nunique()
            n_total = len(train_col)

            if n_unique >= self.high_cardinality_threshold:
                cardinality_ratio = n_unique / n_total

                try:
                    grouped = train_data.groupby(col)[self.label_column]

                    if self.problem_type in ["binary", "multiclass", None]:
                        group_purity = grouped.agg(
                            lambda x: x.value_counts().iloc[0] / len(x) if len(x) > 0 else 0
                        )
                        high_purity_groups = (group_purity > 0.95).sum()
                        high_purity_ratio = high_purity_groups / len(group_purity)

                        if high_purity_ratio > 0.1:
                            avg_purity = group_purity.mean()
                            risk_level = (
                                RiskLevel.CRITICAL
                                if high_purity_ratio > 0.5
                                else (RiskLevel.HIGH if high_purity_ratio > 0.2 else RiskLevel.MEDIUM)
                            )
                            risks.append(
                                DataLeakageRisk(
                                    leakage_type=DataLeakageType.ID_HIGH_CARDINALITY_LEAKAGE,
                                    risk_level=risk_level,
                                    affected_columns=[col],
                                    sample_ratio=high_purity_ratio,
                                    description=(
                                        f"High cardinality column '{col}' (n_unique={n_unique}, ratio={cardinality_ratio:.2%}) "
                                        f"has {high_purity_groups} groups with >95% label purity (avg purity: {avg_purity:.2%})"
                                    ),
                                    recommendation=(
                                        f"Column '{col}' appears to be an ID-like field that may be leaking target information. "
                                        "High cardinality columns with high label purity often indicate that the feature "
                                        "is directly derived from or strongly correlated with the target. "
                                        "Consider dropping this column, or verify it would be available at prediction time."
                                    ),
                                    details={
                                        "column": col,
                                        "n_unique": int(n_unique),
                                        "cardinality_ratio": cardinality_ratio,
                                        "high_purity_groups": int(high_purity_groups),
                                        "high_purity_ratio": high_purity_ratio,
                                        "avg_purity": float(avg_purity),
                                    },
                                )
                            )
                    elif self.problem_type == "regression":
                        group_var = grouped.var()
                        group_mean = grouped.mean()
                        overall_mean = train_data[self.label_column].mean()

                        low_var_groups = (group_var < 0.01 * train_data[self.label_column].var()).sum()
                        low_var_ratio = low_var_groups / len(group_var) if len(group_var) > 0 else 0

                        if low_var_ratio > 0.1:
                            risk_level = (
                                RiskLevel.CRITICAL
                                if low_var_ratio > 0.5
                                else (RiskLevel.HIGH if low_var_ratio > 0.2 else RiskLevel.MEDIUM)
                            )
                            risks.append(
                                DataLeakageRisk(
                                    leakage_type=DataLeakageType.ID_HIGH_CARDINALITY_LEAKAGE,
                                    risk_level=risk_level,
                                    affected_columns=[col],
                                    sample_ratio=low_var_ratio,
                                    description=(
                                        f"High cardinality column '{col}' (n_unique={n_unique}, ratio={cardinality_ratio:.2%}) "
                                        f"has {low_var_groups} groups with very low target variance"
                                    ),
                                    recommendation=(
                                        f"Column '{col}' appears to be an ID-like field that may be leaking target information. "
                                        "High cardinality columns with low within-group variance often indicate that the feature "
                                        "is directly derived from the target. "
                                        "Consider dropping this column, or verify it would be available at prediction time."
                                    ),
                                    details={
                                        "column": col,
                                        "n_unique": int(n_unique),
                                        "cardinality_ratio": cardinality_ratio,
                                        "low_var_groups": int(low_var_groups),
                                        "low_var_ratio": low_var_ratio,
                                    },
                                )
                            )

                except (ValueError, TypeError, KeyError):
                    pass

        return risks

    def _detect_feature_target_correlation(self, train_data: pd.DataFrame) -> List[DataLeakageRisk]:
        risks: List[DataLeakageRisk] = []

        feature_columns = [
            col
            for col in train_data.columns
            if col
            not in [
                self.label_column,
                self.sample_weight_column,
                self.groups_column,
            ]
            if col is not None
        ]

        label_data = train_data[self.label_column]
        is_classification = self.problem_type in ["binary", "multiclass", None] and (
            label_data.dtype == object
            or pd.api.types.is_categorical_dtype(label_data)
            or label_data.nunique() <= 20
        )

        high_corr_features = []
        high_corr_details = {}

        for col in feature_columns:
            col_data = train_data[col]

            valid_mask = col_data.notna() & label_data.notna()
            if valid_mask.sum() < 10:
                continue

            col_valid = col_data[valid_mask]
            label_valid = label_data[valid_mask]

            if pd.api.types.is_numeric_dtype(col_valid):
                if is_classification:
                    try:
                        groups = [label_valid == c for c in label_valid.unique()]
                        if len(groups) >= 2:
                            f_stat, p_value = stats.f_oneway(*[col_valid[g] for g in groups if g.sum() > 0])
                            eta_squared = f_stat / (f_stat + (len(label_valid) - 2))

                            if eta_squared > 0.8:
                                risk_level = RiskLevel.CRITICAL if eta_squared > 0.95 else RiskLevel.HIGH
                                high_corr_features.append(col)
                                high_corr_details[col] = {
                                    "method": "eta_squared",
                                    "value": float(eta_squared),
                                    "f_stat": float(f_stat),
                                    "p_value": float(p_value),
                                    "risk_level": risk_level.value,
                                }
                    except (ValueError, TypeError):
                        pass
                else:
                    try:
                        correlation, p_value = pearsonr(col_valid, label_valid)
                        abs_corr = abs(correlation)

                        if abs_corr > 0.8:
                            risk_level = RiskLevel.CRITICAL if abs_corr > 0.95 else RiskLevel.HIGH
                            high_corr_features.append(col)
                            high_corr_details[col] = {
                                "method": "pearson",
                                "value": float(correlation),
                                "abs_value": float(abs_corr),
                                "p_value": float(p_value),
                                "risk_level": risk_level.value,
                            }
                    except (ValueError, TypeError):
                        pass

        if high_corr_features:
            max_risk = max(
                [RiskLevel(d["risk_level"]) for d in high_corr_details.values()],
                key=lambda x: self._risk_level_priority(x),
            )
            avg_corr = np.mean(
                [abs(d.get("value", d.get("abs_value", 0))) for d in high_corr_details.values()]
            )

            risks.append(
                DataLeakageRisk(
                    leakage_type=DataLeakageType.FEATURE_TARGET_CORRELATION,
                    risk_level=max_risk,
                    affected_columns=high_corr_features,
                    sample_ratio=len(high_corr_features) / len(feature_columns) if feature_columns else 0,
                    description=(
                        f"Found {len(high_corr_features)} feature(s) with very high correlation/association with the target "
                        f"(average magnitude: {avg_corr:.4f}). "
                        f"Features: {high_corr_features[:5]}{'...' if len(high_corr_features) > 5 else ''}"
                    ),
                    recommendation=(
                        "High feature-target correlation is not necessarily leakage, but warrants investigation. "
                        "Consider: (1) Are these features derived from the target? "
                        "(2) Would these features be available at prediction time? "
                        "(3) Could this indicate data processing errors (e.g., target was accidentally included as a feature)? "
                        "If these are legitimate predictive features, you may want to check for overfitting."
                    ),
                    details={
                        "n_high_corr_features": len(high_corr_features),
                        "avg_correlation_magnitude": float(avg_corr),
                        "feature_details": high_corr_details,
                    },
                )
            )

        return risks

    def _get_risk_level_from_ratio(self, ratio: float) -> RiskLevel:
        if ratio >= 0.5:
            return RiskLevel.CRITICAL
        elif ratio >= 0.2:
            return RiskLevel.HIGH
        elif ratio >= 0.05:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW

    @staticmethod
    def format_risks_for_log(risks: List[DataLeakageRisk]) -> str:
        if not risks:
            return "No data leakage risks detected."

        lines = ["=" * 80]
        lines.append("DATA LEAKAGE RISK ASSESSMENT")
        lines.append("=" * 80)

        critical_risks = [r for r in risks if r.risk_level == RiskLevel.CRITICAL]
        high_risks = [r for r in risks if r.risk_level == RiskLevel.HIGH]
        medium_risks = [r for r in risks if r.risk_level == RiskLevel.MEDIUM]
        low_risks = [r for r in risks if r.risk_level == RiskLevel.LOW]

        lines.append(
            f"Summary: {len(critical_risks)} CRITICAL, {len(high_risks)} HIGH, "
            f"{len(medium_risks)} MEDIUM, {len(low_risks)} LOW risks"
        )
        lines.append("-" * 80)

        for i, risk in enumerate(risks, 1):
            lines.append(f"\n[{i}] {risk}")
            lines.append(f"    Recommendation: {risk.recommendation}")

        lines.append("\n" + "=" * 80)
        lines.append(
            "NOTE: These are warnings only. Training will continue. "
            "Please review the risks above and take appropriate action if needed."
        )
        lines.append("=" * 80)

        return "\n".join(lines)

    @staticmethod
    def risks_to_dict(risks: List[DataLeakageRisk]) -> List[Dict[str, Any]]:
        return [risk.to_dict() for risk in risks]

    @staticmethod
    def get_overall_risk_level(risks: List[DataLeakageRisk]) -> RiskLevel:
        if not risks:
            return RiskLevel.LOW

        risk_priority = {
            RiskLevel.CRITICAL: 4,
            RiskLevel.HIGH: 3,
            RiskLevel.MEDIUM: 2,
            RiskLevel.LOW: 1,
        }

        max_priority = max(risk_priority.get(r.risk_level, 0) for r in risks)

        for level, priority in risk_priority.items():
            if priority == max_priority:
                return level

        return RiskLevel.LOW
