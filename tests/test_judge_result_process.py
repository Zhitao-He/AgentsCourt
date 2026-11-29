import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / 'AgentsCourt/judge_result_process.py'
spec = importlib.util.spec_from_file_location('judge_result_process', SOURCE)
judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge)


class ModelOutputTests(unittest.TestCase):
    def test_json_and_legacy_formats(self):
        for text in ['{"罪名": "盗窃罪"}', "{'罪名': '盗窃罪'}"]:
            self.assertEqual(judge.safe_parse_model_output(text, dict), {'罪名': '盗窃罪'})
        for text in ['["刑法第二条"]', "['刑法第二条',]"]:
            self.assertEqual(judge.safe_parse_model_output(text, list), ['刑法第二条'])

    def test_rejects_wrong_shapes_and_invalid_output(self):
        for text, expected in [('[]', dict), ('{}', list), ('null', dict),
                               ('{"x": 1}', dict), ('[{}]', list),
                               ('', list), ('not data', dict), (None, dict),
                               ('```json\n{}\n```', dict)]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                judge.safe_parse_model_output(text, expected)

    def test_payloads_never_execute(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'executed'
            payload = f"__import__('pathlib').Path({str(marker)!r}).touch()"
            for text, expected in [(payload, dict), ('{"x": ' + payload + '}', dict),
                                   ('[' + payload + ']', list)]:
                with self.subTest(text=text), self.assertRaises(ValueError):
                    judge.safe_parse_model_output(text, expected)
                self.assertFalse(marker.exists())

    def test_missing_key_fails_before_request(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, 'OPENAI_API_KEY'):
            judge.GPT_4('test')

    def test_client_configuration(self):
        fake = types.ModuleType('openai')
        from unittest.mock import MagicMock
        fake.OpenAI = MagicMock()
        fake.OpenAI.return_value.chat.completions.create.return_value.choices = [
            types.SimpleNamespace(message=types.SimpleNamespace(content=' {} '))]
        with patch.dict(sys.modules, {'openai': fake}), patch.object(judge.time, 'sleep'), \
                patch.dict(os.environ, {'OPENAI_API_KEY': 'test-only'}, clear=True):
            self.assertEqual(judge.GPT_4('test'), '{}')
            fake.OpenAI.assert_called_with(api_key='test-only', base_url='https://api.openai.com/v1')
            with patch.dict(os.environ, {'OPENAI_BASE_URL': 'https://example.test/v1'}):
                judge.GPT_4('test')
                fake.OpenAI.assert_called_with(api_key='test-only', base_url='https://example.test/v1')

    def test_pipeline_accepts_valid_data_and_skips_bad_outputs(self):
        fake_tqdm = types.ModuleType('tqdm')
        fake_tqdm.tqdm = lambda items: items
        number = '(2021)桂05刑终275号'
        cases = [{'案号': number, '类别': '刑事', '一审法院审判结果': '判决'}]
        decisions = {number: '[法官分析]分析\n[审判依据]刑法\n[最终判决]判决'}
        for responses, succeeds in [(['{"罪名":"盗窃罪"}', "['刑法']"], True),
                                    (['[]'], False), (['{}', '{}'], False)]:
            with self.subTest(responses=responses), tempfile.TemporaryDirectory() as tmp:
                Path(tmp, 'SimuCourt1.18(2).json').write_text(json.dumps(cases))
                Path(tmp, 'case_refine.json').write_text(json.dumps(decisions))
                previous = Path.cwd()
                try:
                    os.chdir(tmp)
                    with patch.dict(sys.modules, {'tqdm': fake_tqdm}), \
                            patch.object(judge, 'GPT_4', side_effect=responses), patch('builtins.print'):
                        judge.main()
                    result = json.loads(Path('case_refine_.json').read_text())
                    self.assertEqual(number in result, succeeds)
                    if succeeds:
                        self.assertEqual(result[number]['判决结果'], {'罪名': '盗窃罪'})
                        self.assertEqual(result[number]['审判依据'], ['刑法'])
                finally:
                    os.chdir(previous)


if __name__ == '__main__':
    unittest.main()
