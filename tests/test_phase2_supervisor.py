import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools import phase2_supervisor as s


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / 'logs').mkdir()
        (root / 'release.json').write_text('{}')
        for name, value in [('NS',root),('LOCK',root/'lock'),
                            ('STATE',root/'state.json'),('RELEASE',root/'release.json')]:
            q = patch.object(s,name,value)
            q.start()
            self.addCleanup(q.stop)

    def test_active_runner_blocks_before_gate_or_spawn(self):
        with patch.object(s,'active_runner',return_value=(42,'run_phase2.py --execute')),              patch.object(s,'inspect') as inspect, patch.object(s.subprocess,'Popen') as popen:
            with self.assertRaises(SystemExit):
                s.execute('hdtd')
            inspect.assert_not_called()
            popen.assert_not_called()
        self.assertEqual(json.loads(s.STATE.read_text())['status'],'BLOCKED_RUNNING')

    def test_missing_gate_blocks_without_spawn(self):
        with patch.object(s,'active_runner',return_value=(None,None)),              patch.object(s,'inspect',return_value={'previous_audit':True,'next_preflight':False,'release':False}),              patch.object(s.subprocess,'Popen') as popen:
            with self.assertRaises(SystemExit):
                s.execute('hdtd')
            popen.assert_not_called()
        self.assertEqual(json.loads(s.STATE.read_text())['status'],'BLOCKED_GATE')

    def test_failure_does_not_retry_and_consumes_release(self):
        facts={'previous_audit':True,'next_preflight':True,'release':True}
        proc=Mock(pid=42)
        proc.wait.return_value=7
        with patch.object(s,'active_runner',return_value=(None,None)),              patch.object(s,'inspect',return_value=facts),              patch.object(s.subprocess,'Popen',return_value=proc) as popen,              patch.object(s.subprocess,'check_output',return_value='abc\n'):
            self.assertEqual(s.execute('hdtd'),7)
            with self.assertRaises(SystemExit):
                s.execute('hdtd')
            popen.assert_called_once()
        self.assertEqual(json.loads(s.STATE.read_text())['status'],'FAILED_WAIT_USER')

    def test_training_default_and_encoder_mismatch_rejected(self):
        source=s.SCRIPTS['ths'].read_text()
        root=Path(self.tmp.name)
        changed=root/'train.py'
        changed.write_text(source.replace('default=3200','default=3199',1))
        with patch.dict(s.SCRIPTS,{'ths':changed}):
            self.assertFalse(s.script_defaults_valid('ths'))
        changed.write_text(source.replace('pretrained/roberta-base-uvr-clean',
                                          'pretrained/roberta-base-dapt',1))
        with patch.dict(s.SCRIPTS,{'ths':changed}):
            self.assertFalse(s.script_defaults_valid('ths'))

    def test_release_bound_to_model_audit_preflight_and_code(self):
        root=Path(self.tmp.name)
        gates=root/'gates'
        gates.mkdir()
        audit={'PASS':True,'model':'hu','budget':500,'n_units':15}
        pre={'PASS':True,'model':'ths','budget':500,'git_commit':'abc',
             'train_script_sha256':'hash:train_m1_clean.py',
             'runner_sha256':'hash:run_phase2.py',
             'dataset_manifest_sha256':'hash:HASHES.json',
             'uvr_weight_sha256':'hash:model.safetensors'}
        (gates/'hu_500_AUDIT.json').write_text(json.dumps(audit))
        (gates/'ths_500_PREFLIGHT.json').write_text(json.dumps(pre))
        release={'approved':True,'model':'ths','previous_model':'hu','budget':500,
                 'previous_audit_sha256':'hash:hu_500_AUDIT.json',
                 'next_preflight_sha256':'hash:ths_500_PREFLIGHT.json'}
        s.RELEASE.write_text(json.dumps(release))
        with patch.object(s,'GATES',gates), patch.object(s,'sha',side_effect=lambda p:'hash:'+Path(p).name), \
             patch.object(s.subprocess,'check_output',return_value='abc\n'):
            self.assertEqual(s.release_valid('ths'),(True,'PASS'))
            release['previous_audit_sha256']='wrong'
            s.RELEASE.write_text(json.dumps(release))
            self.assertFalse(s.release_valid('ths')[0])
            release['previous_audit_sha256']='hash:hu_500_AUDIT.json'
            release['model']='hdtd'
            s.RELEASE.write_text(json.dumps(release))
            self.assertFalse(s.release_valid('ths')[0])

    def test_audit_report_failure_stops_without_next_model(self):
        facts={'previous_audit':True,'next_preflight':True,'release':True}
        proc=Mock(pid=44)
        proc.wait.return_value=0
        with patch.object(s,'active_runner',return_value=(None,None)), \
             patch.object(s,'inspect',return_value=facts), \
             patch.object(s.subprocess,'Popen',return_value=proc) as popen, \
             patch.object(s.subprocess,'check_output',return_value='abc\n'), \
             patch.object(s,'BudgetProtocol',side_effect=lambda _,seed,fold:(seed,fold)), \
             patch.object(s,'ths_student_valid',return_value=True), \
             patch.object(s,'write_audit',side_effect=OSError('disk failure')), \
             patch.object(s,'preflight_valid') as next_preflight:
            self.assertEqual(s.execute('ths'),3)
            popen.assert_called_once()
            next_preflight.assert_not_called()
        self.assertEqual(json.loads(s.STATE.read_text())['status'],'AUDIT_REPORT_FAILED_WAIT_USER')

    def test_success_waits_for_user_after_15_units(self):
        facts={'previous_audit':True,'next_preflight':True,'release':True}
        proc=Mock(pid=43)
        proc.wait.return_value=0
        with patch.object(s,'active_runner',return_value=(None,None)),              patch.object(s,'inspect',return_value=facts),              patch.object(s.subprocess,'Popen',return_value=proc) as popen,              patch.object(s.subprocess,'check_output',return_value='abc\n'),              patch.object(s,'BudgetProtocol',side_effect=lambda _,seed,fold:(seed,fold)),              patch.object(s,'ths_student_valid',return_value=True) as verify, \
             patch.object(s,'write_audit',return_value='audithash'), \
             patch.object(s,'preflight_valid',return_value=(True,'PASS')):
            self.assertEqual(s.execute('ths'),0)
            popen.assert_called_once()
            self.assertEqual(verify.call_count,15)
        state=json.loads(s.STATE.read_text())
        self.assertEqual((state['status'],state['n_units']),('COMPLETE_WAIT_USER',15))
        self.assertEqual(state['audit_sha256'],'audithash')


if __name__ == '__main__':
    unittest.main()
