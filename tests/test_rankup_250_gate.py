import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import rankup_250_gate as gate

class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        gates = root / 'model_gates'
        gates.mkdir()
        (root / 'm1_v2_final').mkdir()
        (root / 'm1_v2_final/SUPERVISOR_STOP').touch()
        prev = gates / 'hdtd_250_AUDIT.json'
        pre = gates / 'rankup_250_PREFLIGHT.json'
        prev.write_text(json.dumps({'PASS': True, 'model': 'hdtd', 'budget': 250, 'n_units': 15}))
        sources = {}
        for field in gate.SOURCES:
            p = root / field
            p.write_text(field)
            sources[field] = p
        self.patchers = [patch.object(gate, 'A', root), patch.object(gate, 'GATES', gates),
                         patch.object(gate, 'RELEASE', root / 'RANKUP_250_RELEASE.json'),
                         patch.object(gate, 'SOURCES', sources),
                         patch.object(gate.subprocess, 'check_output', return_value='abc\n')]
        for p in self.patchers:
            p.start()
            self.addCleanup(p.stop)
        pre.write_text(json.dumps({'PASS': True, 'model': 'rankup', 'budget': 250,
                                   'git_commit': 'abc',
                                   **{field: gate.sha(p) for field, p in sources.items()}}))
        self.release = {'approved': True, 'model': 'rankup', 'budget': 250,
                        'previous_model': 'hdtd', 'previous_budget': 250,
                        'previous_audit_sha256': gate.sha(prev),
                        'next_preflight_sha256': gate.sha(pre)}
        self.save()

    def save(self):
        gate.RELEASE.write_text(json.dumps(self.release))

    def test_exact_release_passes(self):
        self.assertEqual(gate.release_valid(), (True, 'PASS'))

    def test_wrong_predecessor_or_budget_rejected(self):
        self.release['previous_model'] = 'pce'
        self.save()
        self.assertFalse(gate.release_valid()[0])
        self.release['previous_model'] = 'hdtd'
        self.release['budget'] = 500
        self.save()
        self.assertFalse(gate.release_valid()[0])

    def test_stale_hash_and_changed_source_rejected(self):
        self.release['previous_audit_sha256'] = 'wrong'
        self.save()
        self.assertFalse(gate.release_valid()[0])
        self.release['previous_audit_sha256'] = gate.sha(gate.GATES / 'hdtd_250_AUDIT.json')
        self.save()
        next(iter(gate.SOURCES.values())).write_text('changed')
        self.assertFalse(gate.release_valid()[0])

    def test_stop_removed_rejected(self):
        (gate.A / 'm1_v2_final/SUPERVISOR_STOP').unlink()
        self.assertFalse(gate.release_valid()[0])

if __name__ == '__main__':
    unittest.main()
