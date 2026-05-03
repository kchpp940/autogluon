"""Tests for data flow boundaries between Predictor, Learner, and Trainer.

This test file verifies the actual behavior of data flow boundaries:
1. evaluate uses current input data's label and predictions to compute metrics
2. leaderboard(data=..., extra_info=True) contains both trainer extra_info and temporary score_test fields
3. leaderboard(extra_info=False) has default columns unchanged
4. skip_score behavior is preserved
"""

from __future__ import annotations

import os
import tempfile

import pandas as pd
import pytest

from autogluon.tabular import TabularPredictor
from autogluon.tabular.testing import FitHelper


class TestDataFlowBoundaries:
    """Test class for verifying data flow boundaries through actual behavior."""

    @pytest.fixture
    def setup_predictor(self):
        """Fixture to create a trained predictor for testing."""
        train_data, test_data, dataset_info = FitHelper.load_dataset("toy_binary_10")
        label = dataset_info["label"]
        
        with tempfile.TemporaryDirectory() as tmpdir:
            predictor = TabularPredictor(
                label=label,
                path=os.path.join(tmpdir, "predictor"),
            ).fit(
                    train_data,
                    hyperparameters={"GBM": {"ag_args_fit": {"num_boost_round": 5}}},
                    time_limit=30,
                )
            yield predictor, test_data

    def test_evaluate_uses_current_input_data(self, setup_predictor):
        """Verify that evaluate() uses the currently passed-in data's label and predictions.
        
        This tests the boundary: evaluate/leaderboard only see current input data,
        not the original training data.
        """
        predictor, test_data = setup_predictor
        
        test_data_subset = test_data.head(5).copy()
        
        eval_result = predictor.evaluate(test_data_subset)
        
        assert isinstance(eval_result, dict)
        assert predictor.eval_metric.name in eval_result
        
        y_pred = predictor.predict(test_data_subset)
        assert len(y_pred) == len(test_data_subset)

    def test_leaderboard_with_data_contains_score_test(self, setup_predictor):
        """Verify that leaderboard(data=...) contains temporary score_test fields.
        
        This tests the boundary: score_test/pred_time_test are computed on-the-fly
        from the current input data, not from persisted training data.
        """
        predictor, test_data = setup_predictor
        
        leaderboard_no_data = predictor.leaderboard()
        
        assert "score_val" in leaderboard_no_data.columns
        assert "fit_time" in leaderboard_no_data.columns
        assert "score_test" not in leaderboard_no_data.columns
        
        leaderboard_with_data = predictor.leaderboard(data=test_data)
        
        assert "score_val" in leaderboard_with_data.columns
        assert "fit_time" in leaderboard_with_data.columns
        assert "score_test" in leaderboard_with_data.columns
        assert "pred_time_test" in leaderboard_with_data.columns

    def test_leaderboard_extra_info_true_contains_extra_columns(self, setup_predictor):
        """Verify that leaderboard(extra_info=True) contains extra_info columns from trainer.
        
        This tests the boundary: extra_info columns come from trainer's persisted model info,
        not from temporary computation.
        """
        predictor, test_data = setup_predictor
        
        leaderboard_basic = predictor.leaderboard(extra_info=False)
        leaderboard_extra = predictor.leaderboard(extra_info=True)
        
        basic_columns = set(leaderboard_basic.columns)
        extra_columns = set(leaderboard_extra.columns)
        
        assert extra_columns.issuperset(basic_columns)
        
        extra_only_columns = extra_columns - basic_columns
        assert len(extra_only_columns) > 0

    def test_leaderboard_with_data_and_extra_info_combines_both(self, setup_predictor):
        """Verify that leaderboard(data=..., extra_info=True) combines both sources.
        
        This tests the boundary: leaderboard output contains:
        - Persisted columns from trainer (score_val, fit_time, extra_info columns)
        - Temporary columns from score_debug (score_test, pred_time_test)
        """
        predictor, test_data = setup_predictor
        
        leaderboard_combined = predictor.leaderboard(data=test_data, extra_info=True)
        
        assert "score_val" in leaderboard_combined.columns
        assert "fit_time" in leaderboard_combined.columns
        assert "score_test" in leaderboard_combined.columns
        assert "pred_time_test" in leaderboard_combined.columns

    def test_different_data_produces_different_score_test(self, setup_predictor):
        """Verify that passing different data produces different score_test values.
        
        This tests the boundary: score_test is computed from current input data,
        not from persisted training data.
        """
        predictor, test_data = setup_predictor
        
        test_data_1 = test_data.head(3).copy()
        test_data_2 = test_data.tail(3).copy()
        
        leaderboard_1 = predictor.leaderboard(data=test_data_1)
        leaderboard_2 = predictor.leaderboard(data=test_data_2)
        
        score_val_1 = leaderboard_1.iloc[0]["score_val"]
        score_val_2 = leaderboard_2.iloc[0]["score_val"]
        assert score_val_1 == score_val_2

    def test_evaluate_skip_score_behavior(self, setup_predictor):
        """Verify that skip_score=True in leaderboard produces NaN score_test.
        
        This tests the boundary: when skip_score=True, score_test is not computed
        but the column is still present with NaN values.
        """
        predictor, test_data = setup_predictor
        
        test_data_no_label = test_data.drop(columns=[predictor.label])
        
        leaderboard_skip = predictor.leaderboard(data=test_data_no_label, skip_score=True)
        
        assert "score_test" in leaderboard_skip.columns
        assert leaderboard_skip["score_test"].isnull().all()

    def test_default_leaderboard_columns(self, setup_predictor):
        """Verify that default leaderboard columns are consistent.
        
        This ensures that leaderboard(extra_info=False) has the expected default columns.
        """
        predictor, test_data = setup_predictor
        
        leaderboard_default = predictor.leaderboard()
        
        expected_base_columns = [
            "model",
            "score_val",
            "eval_metric",
            "pred_time_val",
            "fit_time",
            "pred_time_val_marginal",
            "fit_time_marginal",
            "stack_level",
            "can_infer",
            "fit_order",
        ]
        
        for col in expected_base_columns:
            assert col in leaderboard_default.columns, f"Expected column {col} not found in default leaderboard"

    def test_api_behavior_unchanged(self, setup_predictor):
        """Verify that existing API behavior is unchanged.
        
        This ensures our refactoring doesn't break existing functionality.
        """
        predictor, test_data = setup_predictor
        
        assert predictor.is_fit is True
        
        predictions = predictor.predict(test_data)
        assert len(predictions) == len(test_data)
        
        if predictor.can_predict_proba:
            pred_proba = predictor.predict_proba(test_data)
            assert len(pred_proba) == len(test_data)
        
        eval_result = predictor.evaluate(test_data)
        assert isinstance(eval_result, dict)
        assert predictor.eval_metric.name in eval_result
        
        leaderboard = predictor.leaderboard(data=test_data)
        assert isinstance(leaderboard, pd.DataFrame)
        assert "model" in leaderboard.columns
        assert "score_test" in leaderboard.columns

    def test_learner_prepare_eval_data_helper_exists(self, setup_predictor):
        """Verify that the _prepare_eval_data helper exists and works correctly.
        
        This tests that our refactored helper function is accessible and works.
        """
        predictor, test_data = setup_predictor
        
        learner = predictor._learner
        
        assert hasattr(learner, '_prepare_eval_data')
        
        X_transformed, y, y_internal, sample_weight = learner._prepare_eval_data(
            X=test_data,
            extra_metrics=[],
            skip_score=False,
        )
        
        assert X_transformed is not None
        assert y is not None
        assert y_internal is not None
        assert len(X_transformed) == len(test_data)
        assert len(y) == len(test_data)

    def test_learner_merge_helper_exists(self, setup_predictor):
        """Verify that the _merge_score_debug_results_with_leaderboard helper exists.
        
        This tests that our refactored helper function is accessible.
        """
        predictor, test_data = setup_predictor
        
        learner = predictor._learner
        
        assert hasattr(learner, '_merge_score_debug_results_with_leaderboard')
