"""Policy regression: synthetic scores/geometry, no downloads or GPU needed."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import multimodel_product_core as core


def feature(text='', entity=None, *, box=(250, 450, 750, 550), scores=None, faces=None):
    return {'status': 'ok', 'width': 1600, 'height': 1600,
            'style_scores': scores or {'name_design': .15, 'generic_text': .08, 'fine_art': .04},
            'ocr': [{'text': text, 'score': .98, 'bbox': list(box), 'entities': [entity] if entity else []}] if text else [],
            'faces': faces or []}


def entity(text, score=.98, start=0):
    return {'text': text, 'score': score, 'char_start': start, 'char_end': start+len(text)}


def photo_face(ai=None, kind='human_photo'):
    face = {'bbox': [400, 350, 600, 600], 'det_score': .95,
            'style_scores': {kind: .15, 'other': .07, 'animal': .04}}
    if kind != 'human_photo':
        face['style_scores']['human_photo'] = .06
    if ai is not None:
        face['ai_probability'] = ai
    return face


class NamePolicyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = core.Config()

    def test_partial_token_is_not_a_person_name(self):
        result = core.classify_features(feature('Mahjong', entity('Ma')), self.cfg)
        self.assertEqual(result['predicted_label'], 'fixed')
        self.assertEqual(result['eligible_names'], [])
        self.assertIn('partial_word', result['decision_reason'])

    def test_single_initial_is_not_a_complete_name(self):
        result = core.classify_features(feature('M', entity('M')), self.cfg)
        self.assertEqual(result['predicted_label'], 'fixed')

    def test_person_name_must_be_exact_ocr_substring(self):
        self.assertFalse(core.whole_name_span('Olivia', entity('Olivier')))
        self.assertFalse(core.whole_name_span('xxOlivia', entity('Olivia', start=2)))
        self.assertTrue(core.whole_name_span('For Olivia!', entity('Olivia', start=4)))

    def test_foreground_uppercase_name_is_accepted(self):
        result = core.classify_features(feature('AVERY', entity('AVERY')), self.cfg)
        self.assertEqual(result['predicted_label'], 'personalized')
        self.assertEqual(result['eligible_names'], ['AVERY'])

    def test_lower_ner_score_needs_strong_visual_context(self):
        good = feature('Olivia Rose', entity('Olivia Rose', .75))
        self.assertEqual(core.classify_features(good, self.cfg)['predicted_label'], 'personalized')
        good['style_scores']['generic_text'] = .145
        self.assertEqual(core.classify_features(good, self.cfg)['predicted_label'], 'fixed')

    def test_quote_does_not_cancel_an_independent_recipient_name(self):
        case = feature('I AM Olivia Rose', entity('Olivia Rose', start=5),
                       scores={'name_design': .09, 'generic_text': .082, 'fine_art': .03})
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'personalized')

    def test_tiny_sticker_label_is_not_a_recipient_name(self):
        case = feature('Olivia', entity('Olivia'), box=(480, 810, 520, 825),
                       scores={'name_design': .08, 'other': .11, 'sticker_pattern': .13})
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'fixed')

    def test_product_word_does_not_become_a_name(self):
        self.assertEqual(core.classify_features(feature('Calendar', entity('Calendar')), self.cfg)['predicted_label'], 'fixed')

    def test_linguistic_name_probe_cannot_turn_a_slogan_into_a_name(self):
        for text in ['focus', 'Walk', 'FRONT', 'SUPPORT SMALL', 'Christ']:
            with self.subTest(text=text):
                candidate = {**entity(text), 'source': 'context_ner'}
                result = core.classify_features(feature(text, candidate), self.cfg)
                self.assertEqual(result['predicted_label'], 'fixed')

    def test_visual_layout_alone_cannot_invent_a_recipient_from_a_sentence(self):
        case = feature('Brilliant leafy', scores={'name_design': .20, 'generic_text': .08})
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'fixed')

    def test_botanical_name_is_not_a_recipient_in_a_plant_identification_print(self):
        case = feature('ROSEMARY', entity('ROSEMARY'), scores={
            'name_design': .10, 'generic_text': .17, 'pet_name_design': .08})
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'fixed')

    def test_public_credit_context_blocks_even_a_confident_ner_entity(self):
        case = feature('Olivia Rose', entity('Olivia Rose'), scores={
            'name_design': .09, 'public_poster': .16, 'artist_credit': .11})
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'fixed')

    def test_legible_pet_caption_without_ner_confirmation_requires_review(self):
        case = feature('Piper', scores={'pet_name_design': .16, 'name_design': .08, 'fine_art': .09, 'generic_text': .04})
        result = core.classify_features(case, self.cfg)
        self.assertEqual(result['predicted_label'], 'fixed')
        self.assertEqual(result['eligible_names'], [])
        self.assertEqual(result['needs_review'], 'yes')

    def test_gliner_can_confirm_a_name_missed_by_news_ner(self):
        case = feature('Piper', scores={'pet_name_design': .16, 'name_design': .08, 'fine_art': .09})
        core.merge_verified_names(case, 'Piper', [{'text':'Piper','start':0,'end':5,'label':'pet name','score':.64}])
        result = core.classify_features(case, self.cfg)
        self.assertEqual(result['predicted_label'], 'personalized')
        self.assertEqual(result['eligible_names'], ['Piper'])

    def test_gliner_organization_is_not_a_person_and_offsets_stay_literal(self):
        case = feature('Cafe ACME')
        core.merge_verified_names(case, 'Cafe ACME', [{'text':'ACME','start':5,'end':9,'label':'organization','score':.98}])
        self.assertEqual(core.classify_features(case,self.cfg)['predicted_label'], 'fixed')
        with self.assertRaises(ValueError):
            core.merge_verified_names(case,'Cafe OTHER',[])

    def test_gliner_partial_word_is_still_rejected(self):
        case = feature('Mahjong')
        core.merge_verified_names(case,'Mahjong',[{'text':'Ma','start':0,'end':2,'label':'person','score':.98}])
        self.assertEqual(core.classify_features(case,self.cfg)['predicted_label'],'fixed')

    def test_gliner_multiline_person_preserves_each_ocr_line(self):
        case = feature('Olivia')
        case['ocr'].append({'text':'Rose','score':.99,'bbox':[250,550,750,650],'entities':[]})
        core.merge_verified_names(case,'Olivia\nRose',[{'text':'Olivia\nRose','start':0,'end':11,'label':'person','score':.8}])
        self.assertEqual(case['ocr'][1]['entities'][0]['char_start'],0)
        self.assertEqual(case['ocr'][1]['entities'][0]['text'],'Rose')
        self.assertEqual(core.classify_features(case,self.cfg)['predicted_label'],'personalized')

    def test_context_ner_cannot_promote_tiny_calendar_words(self):
        candidate = {**entity('Small'), 'source': 'context_ner'}
        case = feature('Small', candidate, box=(100, 620, 135, 640),
                       scores={'name_design': .085, 'public_poster': .062, 'generic_text': .06})
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'fixed')

    def test_foreground_name_on_a_photo_composite_survives_sponsor_logos(self):
        case = feature('Olivia', entity('Olivia'), scores={
            'name_design': .10, 'public_poster': .13, 'brand_logo': .11, 'photo_composite': .17})
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'personalized')

    def test_row_identifiers_never_change_a_decision(self):
        first = feature('Calendar', entity('Calendar'))
        second = {**first, 'source_row_id': 987654, 'expected_label': 'personalized'}
        self.assertEqual(core.classify_features(first, self.cfg)['predicted_label'],
                         core.classify_features(second, self.cfg)['predicted_label'])

    def test_recipient_dedication_in_a_long_line_is_found_without_partial_ner(self):
        case = feature('THANK YOU, COACH OLIVIA! SCHOOL TEAM CLASS OF 2027',
                       scores={'name_design': .10, 'brand_logo': .07, 'generic_text': .06})
        result = core.classify_features(case, self.cfg)
        self.assertEqual(result['predicted_label'], 'personalized')
        self.assertIn('OLIVIA', result['eligible_names'])

    def test_author_of_a_quotation_is_not_a_recipient(self):
        text = '"A famous quotation goes here about working together." — Olivia Rose'
        case = feature(text, entity('Olivia Rose', start=text.index('Olivia')))
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'fixed')

    def test_corner_copyright_is_still_excluded(self):
        case = feature('Signed by Olivia', entity('Olivia', start=10), box=(20, 900, 250, 950),
                       scores={'name_design': .04, 'fine_art': .12})
        result = core.classify_features(case, self.cfg)
        self.assertEqual(result['predicted_label'], 'fixed')
        self.assertEqual(result['signature_detected'], 'yes')

    def test_names_remain_independent_of_an_illustrated_face(self):
        case = feature('Olivia', entity('Olivia'), faces=[photo_face(.99, 'illustration')])
        result = core.classify_features(case, self.cfg)
        self.assertEqual(result['predicted_label'], 'personalized')
        self.assertEqual(result['human_face_detected'], 'no')

    def test_context_ner_never_returns_the_probe_sentence(self):
        worker = object.__new__(core.ModelBundle)
        worker.cfg = self.cfg
        calls = []
        def recognize(lines):
            calls.append(lines)
            if len(calls) == 1:
                return [[] for _ in lines]
            return [[entity('Olivia', .99, text.index('Olivia'))] for text in lines]
        worker._ner_names_raw = recognize
        result = worker.human_names(['OLIVIA'])
        self.assertEqual(result[0][0]['text'], 'OLIVIA')
        self.assertEqual(result[0][0]['char_start'], 0)
        self.assertEqual(result[0][0]['char_end'], 6)


class FacePolicyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = core.Config()

    def test_small_real_face_in_a_photo_collage_can_pass_without_ai_score(self):
        case = feature(scores={'private_photo': .15, 'fine_art': .04, 'public_poster': .05}, faces=[photo_face()])
        result = core.classify_features(case, self.cfg)
        self.assertEqual(result['predicted_label'], 'personalized')
        self.assertEqual(result['needs_review'], 'yes')
        self.assertIn('không có điểm AI', result['note'])

    def test_strong_global_photo_similarity_cannot_override_high_ai_score(self):
        case = feature(scores={'private_photo': .07, 'photo_composite': .16, 'public_poster': .09}, faces=[photo_face(.97)])
        result = core.classify_features(case, self.cfg)
        self.assertEqual(result['predicted_label'], 'fixed')
        self.assertEqual(result['ai_face_detected'], 'yes')
        self.assertEqual(result['needs_review'], 'yes')

    def test_nearly_tied_movie_and_personal_photo_is_not_sufficient(self):
        case = feature(scores={'private_photo': .10, 'public_poster': .11}, faces=[photo_face(.001)])
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'fixed')

    def test_near_photographic_cutout_has_consistent_ai_and_decision_eligibility(self):
        face = photo_face(.02)
        face['style_scores'] = {'human_photo':.095,'illustration':.10,'other':.03}
        case = feature(scores={'photo_composite':.12,'private_photo':.04,'public_poster':.11},faces=[face])
        self.assertTrue(core.plausible_photo_cutout(case['style_scores'],face['style_scores']))
        self.assertEqual(core.classify_features(case,self.cfg)['predicted_label'],'personalized')
        del face['ai_probability']
        self.assertEqual(core.classify_features(case,self.cfg)['predicted_label'],'fixed')

    def test_painted_context_cannot_use_a_cutout_exception(self):
        scores={'photo_composite':.10,'private_photo':.04,'fine_art':.15}
        self.assertFalse(core.plausible_photo_cutout(scores,{'human_photo':.12,'illustration':.12}))

    def test_archival_celebrity_poster_is_still_fixed(self):
        case = feature(scores={'private_photo': .07, 'photo_composite': .05, 'public_poster': .16}, faces=[photo_face(.001)])
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'fixed')

    def test_illustration_cannot_pass_as_a_photo_from_global_context_alone(self):
        case = feature(scores={'private_photo': .16, 'public_poster': .03}, faces=[photo_face(.01, 'illustration')])
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'fixed')

    def test_high_ai_score_without_clear_personal_context_is_rejected(self):
        case = feature(scores={'private_photo': .09, 'photo_composite': .09, 'fine_art': .09}, faces=[photo_face(.99)])
        self.assertEqual(core.classify_features(case, self.cfg)['predicted_label'], 'fixed')

    def test_bad_image_keeps_a_blank_label(self):
        result = core.classify_features({'status': 'download_error', 'note': 'HTTP 404'}, self.cfg)
        self.assertEqual(result['predicted_label'], '')


class CachePolicyTests(unittest.TestCase):
    def test_ocr_recovery_is_bounded(self):
        with self.assertRaises(ValueError):
            core.Config(ocr_recovery_passes=3).validate()

    def test_feature_and_policy_configuration_invalidate_the_right_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            first = core.RunContext(core.Config(output_root=directory), 'test')
            second = core.RunContext(core.Config(output_root=directory, ocr_recovery_passes=0), 'test')
            third = core.RunContext(core.Config(output_root=directory, name_min_box_area=.003), 'test')
            self.assertNotEqual(first.feature_signature, second.feature_signature)
            self.assertEqual(first.feature_signature, third.feature_signature)
            self.assertNotEqual(first.policy_signature, third.policy_signature)


if __name__ == '__main__':
    unittest.main()
