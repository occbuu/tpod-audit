import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import Workbook

from anchor_tox21 import anchors
from bioactivity_audit import bootstrap_correlation
from endpoint_audit import adaptive, coverage_reference, fitted_curve, summarize
from review_audit import replicate_fit
from toxval_audit import oral_noael
from conditional_curve import ConditionalCurveModel
from evaluate import anchor_agreement, calibrate, conformal_quantile, followup
from run_u2os import endpoints


class EvaluationTests(unittest.TestCase):
    def test_conformal_rank_and_small_calibration_set(self):
        self.assertEqual(conformal_quantile(np.arange(20)), 19)
        self.assertTrue(np.isinf(conformal_quantile(np.arange(18))))

    def test_calibration_rejects_shared_chemical(self):
        rows = pd.DataFrame({"chem": [1, 2]})
        with self.assertRaisesRegex(ValueError, "overlap"):
            calibrate(rows, rows)

    def test_followup_keeps_residual_errors_and_matches_random_budget(self):
        rows = pd.DataFrame({"initial": [2., 4.], "updated": [1.5, 2.5], "width": [1., 2.]})
        result = followup(rows, "initial", "updated", "width", fraction=.5)
        self.assertEqual(result["n_followup"], 1)
        self.assertEqual(result["mean_error"]["triage"], 2.25)
        self.assertEqual(result["mean_error"]["random_expected"], 2.5)

    def test_ridge_sampling_shares_a_donor_across_curve(self):
        residual = np.array([np.full((2, 3), 1), np.full((2, 3), 2)])
        draws = ConditionalCurveModel.sample_mean_curves(
            np.zeros((2, 3)), residual, 12, np.random.default_rng(5))
        self.assertTrue((draws == draws[:, :1, :1]).all())

    def test_held_out_levels_do_not_enter_direct_curve_fit(self):
        grid = np.linspace(-1.5, 2, 8)
        curve = np.tile((3 / (1 + 10.0 ** (2 * (.25 - grid))))[None, :, None], (1, 1, 6))
        observed = [0, 2, 5, 7]
        target = np.full(6, .5)
        first = endpoints(curve.astype(np.float32), observed, grid, target)
        curve[:, [1, 3, 4, 6], :] += 200
        second = endpoints(curve.astype(np.float32), observed, grid, target)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_allclose(first, second)

    def test_anchor_uses_same_matched_cohort_for_all_estimators(self):
        value = np.arange(12, dtype=float)
        test = pd.DataFrame({"chem": value, "reference": value,
                             "median": value, "direct": -value})
        anchor = pd.DataFrame({"chem": value, "bioactivity": value})
        result = anchor_agreement(test, anchor)
        self.assertEqual(result["n_matched"], 12)
        self.assertAlmostEqual(result["joint_rho"], 1)
        self.assertAlmostEqual(result["direct_rho"], -1)
        self.assertAlmostEqual(result["joint_minus_reference"], 0)

    def test_epa_workbook_parses_active_ac50_stored_as_text(self):
        book = Workbook()
        book.active.title = "General"
        book.active.append(["PUBCHEM_ASSAY_NAME", "TOX21_TEST"])
        book.active.append(["PUBCHEM_EXT_DATASOURCE_REGID", "1"])
        results = book.create_sheet("Results")
        results.append(["tag", "PUBCHEM_ACTIVITY_OUTCOME", "PUBCHEM_ACTIVITY_URL", "AC50"])
        results.append(["RESULT_UNIT", None, None, "MICROMOLAR"])
        synthetic_url = "https://example.test/DTXSID999999999"
        results.append(["1", "2", synthetic_url, "10.0"])
        results.append(["2", "1", synthetic_url, "0.01"])
        binary = BytesIO()
        book.save(binary)
        with TemporaryDirectory() as root:
            path = Path(root) / "assays.zip"
            with ZipFile(path, "w") as z:
                z.writestr("assay.xlsx", binary.getvalue())
            table, meta = anchors(path, {"DTXSID999999999"})
        self.assertEqual(meta["n_tox21_assays"], 1)
        self.assertAlmostEqual(table.iloc[0]["minimum"], 1.0)


class EndpointAuditTests(unittest.TestCase):
    def test_added_late_crossings_change_percentile_but_not_fixed_rank(self):
        early = np.linspace(-1.5, -1.1, 20)
        values = np.vstack([np.r_[early, np.full(400, np.nan)],
                            np.r_[early, np.linspace(-.5, 1, 400)]])
        p5 = summarize(values)
        self.assertGreater(p5[1], p5[0])
        np.testing.assert_allclose(summarize(values, rank=20), [-1.1, -1.1])
        self.assertTrue(np.isnan(summarize(values[:, :19], rank=20)).all())

    def test_fitted_baseline_rejects_constant_nonzero_signal(self):
        grid = np.linspace(-1.5, 2, 8)
        curve = np.ones((1, 8, 2))
        self.assertTrue(fitted_curve(curve, range(8), grid)[3].all())
        self.assertFalse(fitted_curve(curve, range(8), grid, constant=True)[3].any())

    def test_anchor_delta_resamples_both_endpoints_on_identical_chemicals(self):
        x = np.arange(15)
        stats = bootstrap_correlation(pd.DataFrame({"anchor": x, "p5_1": -x, "rank20_2": x}))
        self.assertAlmostEqual(stats["p5_1"], -1)
        self.assertAlmostEqual(stats["rank20_2"], 1)
        np.testing.assert_allclose(stats["rank_minus_p5_ci"], [2, 2])


    def test_free_offset_mean_fit_needs_more_than_four_levels(self):
        grid = np.linspace(-1.5,2,8)
        with self.assertRaisesRegex(ValueError,"more than four concentrations"):
            fitted_curve(np.ones((1,8,2)),[0,2,5,7],grid,constant=True)
        levels = np.array([0,2,5,7])
        signal = 0.5 + 3/(1+10**(2*(.5-grid)))
        wells = signal[None,:,None,None]+np.array([-.02,0,.02])[None,None,:,None]
        fit, screen = replicate_fit(wells,levels,grid,offset=True)
        self.assertTrue(fit[-1].item())
        self.assertTrue(screen.item())

    def test_split_conformal_predictive_coverage_reference(self):
        np.testing.assert_allclose(coverage_reference(85,93,.95),[82/93,1])
        self.assertEqual(coverage_reference(85,93,.99),[1.,1.])

    def test_viability_and_filtered_anchor_difference_uses_a_paired_bootstrap(self):
        x = np.arange(12, dtype=float)
        frame = pd.DataFrame({"rank20_2":x, "specific_p5":x, "cytotoxicity_p5":-x})
        result = bootstrap_correlation(frame)
        self.assertEqual(result["n"],12)
        np.testing.assert_allclose(result["viability_minus_filtered_ci"],[-2.,-2.])

    def test_adaptive_scores_share_a_pooled_calibration_set(self):
        x = np.arange(32, dtype=float)
        frame = pd.DataFrame({"reference": x, "median": x - .25,
                              "lo": x - .5, "hi": x, "obs_norm": x})
        frame.loc[0, "lo"] = np.nan
        result = adaptive(x, x / 4 + .2, frame, frame.iloc[-10:])
        self.assertEqual(result["n_calibration"], 31)
        self.assertEqual(result["n"], 10)
        self.assertEqual(result["constant"]["coverage"], 1.)
        self.assertEqual(result["raw_width"]["coverage"], 1.)

    def test_toxval_anchor_keeps_exact_oral_rat_noaels(self):
        book = Workbook()
        book.active.title = "toxval"
        book.active.append(["DTXSID", "SOURCE", "SPECIES_COMMON", "EXPOSURE_ROUTE",
                            "TOXVAL_TYPE", "QUALIFIER", "TOXVAL_UNITS", "STUDY_TYPE",
                            "TOXVAL_NUMERIC", "SOURCE_HASH"])
        valid = ["DTXSID999999999", "ToxRefDB", "Rat", "oral", "NOAEL", "=",
                 "mg/kg-day", "chronic", 20, "study A"]
        book.active.append(valid)
        book.active.append([*valid[:8], 10, "study A"])
        book.active.append([*valid[:8], 30, "study B"])
        book.active.append([*valid[:5], ">=", *valid[6:8], 100, "study C"])
        with TemporaryDirectory() as root:
            path = Path(root) / "toxval.xlsx"
            book.save(path)
            anchor, meta = oral_noael(path, {valid[0]})
        self.assertEqual(meta["n_source_records"], 2)
        self.assertAlmostEqual(anchor.oral_rat_noael.iloc[0], np.log10(20))


if __name__ == "__main__":
    unittest.main()
