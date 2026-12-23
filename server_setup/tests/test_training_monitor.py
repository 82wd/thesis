import importlib.util
from pathlib import Path
import tempfile
import unittest
import os

spec = importlib.util.spec_from_file_location('monitor', Path(__file__).parents[1] / 'training_monitor.py')
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)

ROW = '[train: 1, 50 / 1875] FPS: 58.3 , TotalTime: 0.55 , Loss/total: 1.5 , Loss/giou: 0.37 , IoU: 0.67 , Loss/ss: 0.01\n'


class MonitorTests(unittest.TestCase):
    def test_metric_boundary(self):
        self.assertEqual(monitor.parse(ROW)['train']['metrics']['IoU'], 0.67)

    def test_stale_suppresses_eta_and_does_not_write(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            log = run / 'train.log'
            log.write_text(ROW)
            os.utime(log, (1000, 1000))
            before = log.read_bytes(), log.stat().st_mtime
            output = monitor.screen(run, 60, 'rgbt_ss_search', 'test', now=1401)
            self.assertIn('疑似停滞', output)
            self.assertIn('时间估算：暂无', output)
            self.assertEqual(before, (log.read_bytes(), log.stat().st_mtime))

    def test_completion_requires_exit_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / 'train.log').write_text(ROW + 'Finished training!\n')
            (run / 'status').write_text('FINISHED exit=0, final_checkpoint=True')
            self.assertNotIn('已完成（', monitor.screen(run, 60, 'cfg', 'test'))
            checkpoints = run / 'output/checkpoints/cfg'
            checkpoints.mkdir(parents=True)
            (checkpoints / 'SEATrack_ep0060.pth.tar').write_bytes(b'placeholder')
            self.assertIn('已完成（', monitor.screen(run, 60, 'cfg', 'test'))

    def test_register_run_layout_and_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            row = ROW.rstrip() + ' , Register/register_norm: 150.1 , Register/patch_norm: 270.2\n'
            (run / 'train.log').write_text(row + 'Finished training!\nREGISTER_TRAIN_COMPLETE\n')
            (run / 'status').write_text('TRAIN_COMPLETE\n')
            self.assertNotIn('已完成（', monitor.screen(run, 60, 'rgbt_register', 'test'))
            checkpoints = run / 'full/checkpoints/rgbt_register'
            checkpoints.mkdir(parents=True)
            (checkpoints / 'SEATrack_ep0060.pth.tar').write_bytes(b'placeholder')
            output = monitor.screen(run, 60, 'rgbt_register', 'test')
            self.assertIn('已完成（', output)
            self.assertIn('寄存器范数 150.10000', output)
            self.assertIn('patch 范数 270.20000', output)

    def test_register_failure_status_suppresses_eta(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / 'train.log').write_text(ROW)
            (run / 'status').write_text('FAILED exit=1\n')
            output = monitor.screen(run, 60, 'rgbt_register', 'test')
            self.assertIn('失败 / 已退出', output)
            self.assertIn('时间估算：暂无', output)

    def test_crash_not_success(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / 'train.log').write_text(ROW + 'Training crashed at epoch 2\nFinished training!\n')
            output = monitor.screen(run, 60, 'cfg', 'test')
            self.assertIn('日志出现错误', output)
            self.assertIn('时间估算：暂无', output)

    def test_parse_mountstats_and_nas_speed(self):
        sample_text = (
            'device 192.168.103.67:/volume1/Documents mounted on /nas with fstype nfs statvers=1.1\n'
            '\tbytes:\t1000 0 0 0 20971520 0 0 0\n'
            '\t        READ: 100 100 0 0 20971520 10 500 800 0\n'
        )
        s1 = monitor.parse_mountstats(sample_text, '/nas')
        self.assertEqual(s1['server_read_bytes'], 20971520)
        self.assertEqual(s1['read_ops'], 100)
        s2 = dict(s1, server_read_bytes=20971520 + 10 * 1024 * 1024, read_ops=150, read_rtt_ms=750, read_exec_ms=1300)
        sampler = monitor.NasSpeedSampler('/nas')
        sampler.sample(now=100.0, nfs=s1, proc={'pids': 3, 'rchar': 0, 'read_bytes': 0}, disk={'total_tib': 140.0, 'avail_tib': 1.5, 'used_pct': 98.9})
        rep = sampler.sample(now=102.0, nfs=s2, proc={'pids': 3, 'rchar': 8 * 1024 * 1024, 'read_bytes': 4 * 1024 * 1024}, disk={'total_tib': 140.0, 'avail_tib': 1.5, 'used_pct': 98.9})
        self.assertAlmostEqual(rep['nfs']['read_mb_s'], 5.0, places=2)
        self.assertAlmostEqual(rep['nfs']['ops_s'], 25.0, places=2)
        self.assertAlmostEqual(rep['nfs']['rtt_ms'], 5.0, places=2)
        self.assertAlmostEqual(rep['nfs']['exec_ms'], 10.0, places=2)
        self.assertAlmostEqual(rep['proc']['rchar_mb_s'], 4.0, places=2)
        self.assertAlmostEqual(rep['proc']['read_mb_s'], 2.0, places=2)

    def test_screen_displays_datatime_and_nas_speed(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            row = '[train: 4, 6950 / 15000] FPS: 1.7 (34.7) , DataTime: 2.205 (0.003) , ForwardTime: 0.168 , TotalTime: 2.375 , Loss/total: 1.27490 , IoU: 0.72293 , Loss/ss: 0.07910 , Loss/ss_weighted: 0.00791\n'
            (run / 'train.log').write_text(row)
            nas_info = {
                'mount_point': '/nas',
                'nfs': {'read_mb_s': 12.34, 'ops_s': 45.6, 'rtt_ms': 8.2, 'exec_ms': 11.5},
                'proc': {'pids': 3, 'rchar_mb_s': 6.78, 'read_mb_s': 5.43},
                'disk': {'total_tib': 140.0, 'avail_tib': 1.42, 'used_pct': 99.0},
            }
            output = monitor.screen(run, 60, 'rgbt_ss_proto', 'ss_proto_20261220', nas_info=nas_info)
            self.assertIn('瞬时 34.7 样本/秒', output)
            self.assertIn('DataTime 2.205s（占 92.8%）', output)
            self.assertIn('12.34 MB/s', output)
            self.assertIn('平均延迟 11.5 ms', output)
            self.assertIn('训练进程树读速（3 进程）', output)
            self.assertIn('剩余 1.42 TiB', output)


if __name__ == '__main__':
    unittest.main()
