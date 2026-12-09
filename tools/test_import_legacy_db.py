import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('legacy_importer', Path(__file__).with_name('import_legacy_db.py'))
IMPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(IMPORTER)

class LegacyPartConversionTests(unittest.TestCase):
    def test_completed_tool_becomes_native_call_and_result(self):
        raw = {'type':'tool','callID':'call-1','tool':'bash','state':{'input':{'command':'pwd'},'output':'/tmp','status':'completed','title':'Working directory','metadata':{'exit':0}}}
        parts = IMPORTER.rust_part_types(raw, 'part-1')
        self.assertEqual([p['type'] for p in parts], ['toolCall','toolResult'])
        self.assertEqual(parts[0]['id'], 'call-1')
        self.assertEqual(parts[0]['input'], {'command':'pwd'})
        self.assertEqual(parts[1]['content'], '/tmp')
        self.assertFalse(parts[1]['is_error'])

    def test_error_tool_sets_error_state(self):
        raw = {'type':'tool','callID':'call-2','tool':'read','state':{'input':{'filePath':'/missing'},'output':'not found','status':'error'}}
        parts = IMPORTER.rust_part_types(raw, 'part-2')
        self.assertTrue(parts[1]['is_error'])

    def test_running_tool_remains_unresolved(self):
        raw = {'type':'tool','callID':'call-3','tool':'bash','state':{'input':{'command':'sleep 1'},'output':'','status':'running'}}
        parts = IMPORTER.rust_part_types(raw, 'part-3')
        self.assertEqual([p['type'] for p in parts], ['toolCall'])

    def test_unknown_part_is_losslessly_wrapped(self):
        raw = {'type':'future-part','opaque':{'value':7}}
        self.assertEqual(IMPORTER.rust_part_types(raw, 'part-4')[0]['data'], raw)

if __name__ == '__main__':
    unittest.main(verbosity=2)
