"""Regression checks for Qwen 3.5 calls after the first camera turn."""

import importlib.util
import os
import unittest

from speech_to_speech.LLM.tool_call import function_call as parser
from speech_to_speech.LLM.tool_call.function_tool import FunctionTool

if os.environ.get("PARSER_MODULE_FILE"):
    spec = importlib.util.spec_from_file_location("patched_parser", os.environ["PARSER_MODULE_FILE"])
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)


class ToolParserTests(unittest.TestCase):
    def test_qwen_camera_followup(self):
        block = "<tool_call>\n<function=camera>\n<parameter=question>What is held now?</parameter>\n</function>\n</tool_call>"
        calls = parser.parse_json_tool_call_block(block)
        self.assertEqual(len(calls), 1)
        tool = FunctionTool(name="camera", description="Take a picture", parameters={
            "type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]
        })
        output = calls[0].to_realtime_function_tool_call([tool])
        self.assertEqual(output.name, "camera")
        self.assertEqual(calls[0].parameters, {"question": "What is held now?"})

    def test_json_still_supported(self):
        calls = parser.parse_json_tool_call_block('<tool_call>{"name":"camera","arguments":{"question":"now?"}}</tool_call>')
        self.assertEqual(calls[0].parameters, {"question": "now?"})

    def test_python_still_supported(self):
        self.assertEqual(parser.parse_function_call("camera(question='now?')")[0].function_name, "camera")

    def test_multiline_and_json_values(self):
        block = '<tool_call><function=example><parameter=question>first\nsecond</parameter><parameter=count>2</parameter><parameter=flags>[true, false]</parameter></function></tool_call>'
        self.assertEqual(parser.parse_json_tool_call_block(block)[0].parameters,
                         {"question": "first\nsecond", "count": 2, "flags": [True, False]})

    def test_incomplete_duplicate_and_extra_text_rejected(self):
        for body in ('<parameter=question>now?', '<parameter=x>1</parameter><parameter=x>2</parameter>',
                     'unexpected <parameter=x>1</parameter>'):
            with self.subTest(body=body):
                self.assertEqual(parser.parse_json_tool_call_block(f'<tool_call><function=camera>{body}</function></tool_call>'), [])

    def test_unknown_tool_rejected(self):
        call = parser.parse_json_tool_call_block('<tool_call><function=unknown></function></tool_call>')[0]
        with self.assertRaises(ValueError):
            call.to_realtime_function_tool_call([])

    def test_xml_stream_boundary_with_unbalanced_quote(self):
        block = '<tool_call><function=camera><parameter=question>Read the 6" label</parameter></function></tool_call>'
        self.assertEqual(parser.find_json_tool_call_end(block + 'next'), len(block))
        self.assertIsNone(parser.find_json_tool_call_end(block[:-4]))

    def test_json_stream_boundary_ignores_quoted_tag(self):
        block = '<tool_call>{"name":"camera","arguments":{"question":"read </tool_call>"}}</tool_call>'
        self.assertEqual(parser.find_json_tool_call_end(block + 'next'), len(block))


if __name__ == "__main__":
    unittest.main()
