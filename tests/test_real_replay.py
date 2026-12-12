import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from nexarm_fastrua import real_jobs as jobs
from nexarm_fastrua.real_replay import process_steps


class RecordTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        change = patch.object(jobs, 'DATA', Path(folder.name))
        change.start()
        self.addCleanup(change.stop)
        self.manager = jobs.RealJobs()

    def test_manual_records_are_not_robot_jobs(self):
        entry = self.manager.change_record(dict(action='create', task='手动记录'))
        self.assertIsNone(jobs.RealJobs().job)
        key = entry['id']
        edited = self.manager.change_record(dict(action='edit', id=key, title='标题', task='修订', notes='记录'))
        self.assertEqual(self.manager.list(), [edited])
        self.assertEqual(edited['task'], '修订')
        file = io.BytesIO()
        self.manager.archive(key, file)
        with ZipFile(file) as archive:
            self.assertEqual(json.loads(archive.read('job.json'))['notes'], '记录')
            self.assertEqual(json.loads(archive.read('steps.json'))[0]['stage'], '结果')
        self.manager.change_record(dict(action='delete', id=key))
        self.assertEqual(self.manager.list(), [])
        self.assertTrue((jobs.DATA/'.trash'/key/'job.json').exists())
        with self.assertRaises(ValueError):
            jobs.media_path('.trash/'+key+'/job.json')

    def test_protect_unfinished_jobs_and_preserve_real_commands(self):
        key = '123'
        folder = jobs.DATA/key
        folder.mkdir()
        jobs.save_job(folder, dict(id=key, state='completed', task='原始指令'))
        manager = jobs.RealJobs()
        manager.writing.add(key)
        for action in ('edit', 'delete'):
            with self.assertRaises(ValueError):
                manager.change_record(dict(action=action, id=key))
        manager.writing.clear()
        with self.assertRaises(ValueError):
            manager.change_record(dict(action='edit', id=key, task='改写'))
        manager.change_record(dict(action='edit', id=key, title='新标题'))
        self.assertEqual(manager.job['title'], '新标题')
        self.assertEqual(manager.job['task'], '原始指令')
        manager.change_record(dict(action='delete', id=key))
        self.assertIsNone(manager.job)

    def test_bad_paths(self):
        for key in ('', '../other', '1/../2', '１２', None):
            with self.assertRaises(ValueError):
                self.manager.change_record(dict(action='delete', id=key))


class ReplayTests(unittest.TestCase):
    def test_only_current_call_is_shown_and_new_turn_clears_code(self):
        source = 'robot.goto("left", t["hover_xyz"])\nrobot.gripper("left", "close")'
        message = {'tool_calls': [{'function': {'arguments': json.dumps(dict(code=source))}}]}
        events = [dict(phase='model_decision', t=1, turn=1, message=message),
                  dict(phase='tool_start', t=2, name='goto'),
                  dict(phase='motion_command', t=3, stage='hover', target_pulses=[1, 2]),
                  dict(phase='tool_end', t=4, name='goto', result={'error_mm': 1.2689}),
                  dict(phase='tool_start', t=5, name='gripper'),
                  dict(phase='python_result', t=6, output='ok'),
                  dict(phase='model_request', t=7, turn=2)]
        steps = process_steps(dict(state='running'), events)
        self.assertEqual(steps[2]['code'], source.splitlines()[0])
        self.assertEqual(steps[2]['english'], 'Moving above target')
        self.assertIn('target_pulses', steps[2]['output'])
        self.assertIn('1.269', steps[3]['output'])
        self.assertEqual(steps[4]['code'], source.splitlines()[1])
        self.assertEqual(steps[5]['output'], 'ok')
        self.assertNotIn('code', steps[-1])
        self.assertFalse(steps[-1]['output'])

    def test_segmentation_and_terminal_steps(self):
        events = [dict(phase='sam3', t=1.4, label='D405', detections=[dict(score=.981, box=[1, 2, 3, 4])]),
                  dict(phase='failed', t=1.6, note='执行中断')]
        steps = process_steps(dict(state='failed'), events)
        self.assertEqual([s['stage'] for s in steps], ['感知','结果'])
        self.assertIn('0.981', steps[-1]['output'])
        self.assertEqual(steps[-1]['english'], 'Run interrupted')
        self.assertTrue(steps[-1]['bad'])


if __name__ == '__main__':
    unittest.main()
