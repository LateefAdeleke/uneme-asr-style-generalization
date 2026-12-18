import importlib.util
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'study/tools'))
from audit_predictions import counts,distance,repeats

def load_legacy():
    spec=importlib.util.spec_from_file_location('legacy_metrics',ROOT/'src/asr_pipeline/metrics.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class MetricTests(unittest.TestCase):
    def test_corpus_weighting_is_not_utterance_average(self):
        ce,chars,we,words=counts([{'reference':'a','prediction':'b'},{'reference':'abcdefghij','prediction':'abcdefghij'}])
        self.assertAlmostEqual(ce/chars,1/11);self.assertNotAlmostEqual(ce/chars,.5)
    def test_insertions_can_exceed_one(self):
        self.assertEqual(distance(['a'],['a','b','c']),2)
    def test_accents_and_spaces_are_retained(self):
        self.assertEqual(distance('é ré','éré'),1);self.assertEqual(distance('é','e'),1)
    def test_empty_reference_is_not_silently_removed(self):
        with self.assertRaises(ValueError):counts([{'reference':' ','prediction':'x'}])
    def test_short_phrase_is_not_a_loop(self):
        self.assertEqual(repeats('that is'),(0,0))
        self.assertGreater(repeats('that is '*10)[0],0)
    def test_long_nonrepetitive_text_not_flagged(self):
        self.assertEqual(repeats('one two three four five six seven eight nine'),(0,0))

class LegacyMetricValidation(unittest.TestCase):
    def test_unequal_lengths_raise(self):
        m=load_legacy()
        for fn in [m.cer,m.wer]:
            with self.assertRaises(ValueError):fn(['a','b'],['a'])
    def test_undefined_denominator_raises(self):
        m=load_legacy()
        for fn in [m.cer,m.wer]:
            with self.assertRaises(ValueError):fn([],[])
    def test_valid_scores_remain_standard_ratios(self):
        m=load_legacy();self.assertEqual(m.wer(['a'],['a b c']),2);self.assertAlmostEqual(m.cer(['ab','abcd'],['ac','abcd']),1/6)

if __name__=='__main__':unittest.main()
