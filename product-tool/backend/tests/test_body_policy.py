"""Body review behavior, geometry and asset integrity; no network/GPU required."""
import copy
import hashlib
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import multimodel_product_core as core


def body_feature(*, kind='printed_body', score=.95, bbox=None, body_class='BELLY_EXPOSED'):
    scores = {kind: .24, 'other': .07, 'art_body': .06, 'wearer': .08}
    scores[kind] = .24
    return {'status': 'ok', 'ocr': [], 'faces': [], 'style_scores': {},
        'body_style_scores': scores,
        'bodies': [{'class': body_class, 'det_score': score,
                    'bbox': bbox or [200, 200, 800, 850],
                    'style_scores': {'body_photo': .25, 'art_body': .07, 'other': .05}}]}


class BodyPolicyTests(unittest.TestCase):
    def test_faceless_torso_can_trigger_review_without_claiming_face_detection(self):
        result = core.classify_features(body_feature(), core.Config())
        self.assertEqual(result['predicted_label'], 'personalized')
        self.assertEqual(result['human_face_detected'], 'no')
        self.assertEqual(result['human_body_detected'], 'yes')
        self.assertIn('BELLY_EXPOSED', result['note'])
        self.assertEqual(result['needs_review'], 'yes')

    def test_wearer_is_not_evidence_of_body_print(self):
        result = core.classify_features(body_feature(kind='wearer'), core.Config())
        self.assertEqual(result['predicted_label'], 'fixed')
        self.assertIn('người mẫu', result['note'])

    def test_art_or_skin_like_objects_do_not_trigger_review_label(self):
        for kind in ['art_body', 'other']:
            with self.subTest(kind=kind):
                self.assertEqual(core.classify_features(body_feature(kind=kind), core.Config())['predicted_label'], 'fixed')

    def test_ambiguous_crop_cannot_pass_from_global_prompt_alone(self):
        item = body_feature()
        item['bodies'][0]['style_scores'] = {'body_photo': .12, 'art_body': .14, 'other': .05}
        self.assertEqual(core.classify_features(item, core.Config())['predicted_label'], 'fixed')

    def test_feet_armpits_and_detector_face_classes_do_not_promote(self):
        for name in ['FEET_EXPOSED', 'ARMPITS_EXPOSED', 'FACE_MALE', 'BELLY_COVERED']:
            self.assertEqual(core.classify_features(body_feature(body_class=name), core.Config())['predicted_label'], 'fixed')

    def test_small_low_score_and_invalid_regions_cannot_promote(self):
        for kwargs in [{'score': .3}, {'score': float('nan')}, {'score': 2.},
                       {'bbox': [1, 1, 3, 4]}, {'bbox': [-10, 0, 600, 800]},
                       {'bbox': [10, 10, 10, 900]}]:
            self.assertEqual(core.classify_features(body_feature(**kwargs), core.Config())['predicted_label'], 'fixed')

    def test_disabled_branch_preserves_old_label(self):
        result = core.classify_features(body_feature(), core.Config(body_enabled=False))
        self.assertEqual(result['predicted_label'], 'fixed')
        self.assertEqual(result['human_body_detected'], 'no')

    def test_missing_context_is_reviewed_not_silently_accepted(self):
        item = body_feature()
        del item['body_style_scores']
        result = core.classify_features(item, core.Config())
        self.assertEqual(result['predicted_label'], 'fixed')
        self.assertIn('thiếu ngữ cảnh', result['note'])

    def test_body_rejection_does_not_cancel_an_eligible_name(self):
        item = body_feature(kind='wearer')
        with patch.object(core, 'name_decisions', return_value=([{'text': 'Emily', 'accepted': True}], [], [])):
            self.assertEqual(core.classify_features(item, core.Config())['predicted_label'], 'personalized')

    def test_public_columns_unchanged(self):
        self.assertEqual(len(core.PUBLIC_PRODUCT_COLUMNS), 11)
        self.assertNotIn('human_body_detected', core.PUBLIC_PRODUCT_COLUMNS)

    def test_caches_separate_body_model_changes_from_decision_thresholds(self):
        with tempfile.TemporaryDirectory() as directory:
            first = core.RunContext(core.Config(output_root=directory), 'body-test')
            policy = core.RunContext(core.Config(output_root=directory, body_min_score=.7), 'body-test')
            disabled = core.RunContext(core.Config(output_root=directory, body_enabled=False), 'body-test')
            self.assertEqual(first.feature_signature, policy.feature_signature)
            self.assertNotEqual(first.policy_signature, policy.policy_signature)
            self.assertNotEqual(first.feature_signature, disabled.feature_signature)

    def test_invalid_config_fails_early(self):
        for kwargs in [{'body_enabled': 'yes'}, {'body_min_score': 2}, {'body_max_crops': 0},
                       {'body_max_crops': 9}, {'body_min_area': -1}]:
            with self.assertRaises(ValueError):
                core.Config(**kwargs).validate()

    def test_context_gate_never_skips_a_context_that_could_pass_policy(self):
        cfg = core.Config()
        for positive in [.08, .1, .15, .25]:
            for negative in [.07, .12, .2, .3]:
                scores = {'printed_body': positive, 'body_photo': .05, 'other': negative,
                          'wearer': .04, 'art_body': .03}
                if positive - negative >= cfg.body_context_margin:
                    self.assertTrue(core.body_scan_candidate(scores, cfg))
        self.assertFalse(core.body_scan_candidate({'body_photo': .08, 'other': .3}, cfg))
        self.assertFalse(core.body_scan_candidate({}, cfg))


class BodyGeometryTests(unittest.TestCase):
    def test_wide_image_coordinates_and_class_aware_suppression(self):
        output = np.zeros((22, 4), dtype=np.float32)
        output[:4] = np.array([[160, 161, 160, 90], [80, 80, 80, 290],
                               [100, 100, 100, 30], [80, 80, 80, 30]])
        output[4 + core.BODY_LABELS.index('BELLY_EXPOSED'), :2] = [.9, .8]
        output[4 + core.BODY_LABELS.index('MALE_BREAST_EXPOSED'), 2] = .85
        output[4 + core.BODY_LABELS.index('BELLY_EXPOSED'), 3] = .95  # entirely in bottom padding
        boxes, cut = core.BodyDetector.decode(output, (1000, 500))
        self.assertFalse(cut)
        self.assertEqual(len(boxes), 2)
        self.assertEqual({b['class'] for b in boxes}, {'BELLY_EXPOSED', 'MALE_BREAST_EXPOSED'})
        self.assertEqual(boxes[0]['bbox'], [344, 250, 656, 750])

    def test_channel_order_and_bottom_padding_match_pinned_file_contract(self):
        image = Image.new('RGB', (320, 160), (10, 20, 30))
        blob = core.BodyDetector.preprocess(image)
        np.testing.assert_allclose(blob[:, 0, 0], np.array([30, 20, 10]) / 255, atol=1e-7)
        self.assertTrue(np.all(blob[:, 160:, :] == 0))
        self.assertEqual(blob.shape, (3, 320, 320))

    def test_corrupt_model_output_fails_instead_of_fixed_label(self):
        for output in [np.zeros((23, 4)), np.full((22, 4), np.nan)]:
            with self.assertRaises(RuntimeError):
                core.BodyDetector.decode(output, (500, 500))

    def test_body_only_annotation_is_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'boxes.jpg'
            count = core.draw_raw_boxes(Image.new('RGB', (300, 300), 'white'), body_feature(), destination)
            self.assertEqual(count, 1)
            self.assertTrue(destination.is_file())


class AssetIntegrityTests(unittest.TestCase):
    def test_untrusted_archive_is_rejected(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def raise_for_status(self): pass
            def iter_content(self, _): yield b'not the pinned model'
        with tempfile.TemporaryDirectory() as directory:
            ctx = core.RunContext(core.Config(output_root=directory), 'body-test')
            with patch.object(core.requests, 'get', return_value=Response()), self.assertRaisesRegex(RuntimeError, 'SHA256'):
                core.prepare_body_asset(ctx)


if __name__ == '__main__':
    unittest.main()
