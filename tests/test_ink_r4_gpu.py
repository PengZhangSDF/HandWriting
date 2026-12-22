# SPDX-License-Identifier: AGPL-3.0-only
"""R4 dispatch and rollback tests. The optional smoke test uses the installed GPU."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import struct
import unittest
from unittest.mock import patch, Mock

import numpy as np
from handwriting.render import ink_preload as host
from handwriting.render import ink_release
from handwriting.render import ink_r4_refs
from handwriting import profiles


class DispatchTests(unittest.TestCase):
    def setUp(self):
        host._shutdown()
        host.configure('cpu')
        self.addCleanup(host.configure, 'cpu')
        self.addCleanup(host._shutdown)

    def prepare_examples(self):
        from examples.samples import generate
        from handwriting.training.ink_r4_train import collect

        root = Path(self.enterContext(TemporaryDirectory()))
        p = profiles.Profile("synthetic", "test", root, root)
        self.enterContext(patch.object(profiles, "current", p))
        sources = generate(root / "examples")
        for mode in ink_release.OFFICIAL:
            data, origin = collect(p, mode, sources[mode.split("-")[-1]])
            ink_r4_refs.save(p.models, mode, data, origin)

    def test_cpu_default_and_clean_switch(self):
        self.assertEqual(host.backend_status()['active'], 'cpu')
        host._cache['temporary'] = object()
        host.configure('cuda')
        self.assertEqual(host.backend_status()['active'], 'pending')
        self.assertFalse(host._cache)
        host._cache['temporary'] = object()
        host.configure('cpu')
        self.assertFalse(host._cache)
        self.assertFalse(host.backend_status()['calls'])
        with self.assertRaises(ValueError):
            host.configure('cuda:1')

    def test_only_gpu_worker_has_flag(self):
        self.enterContext(patch.object(ink_release, 'checked_renderer', return_value=ink_release.STORE))
        for requested in (False, True):
            with patch('handwriting.render.ink_preload.subprocess.Popen') as popen, patch('handwriting.render.ink_preload.Thread'):
                popen.return_value.poll.return_value = 0
                host._start(requested)
                args = popen.call_args.args[0]
                self.assertEqual('--cuda' in args, requested)
                self.assertIn('-I', args)
                self.assertIn('-B', args)
                self.assertEqual(Path(args[0]).parent.parent, ink_release.STORE)
                self.assertNotIn('PYTHONPATH', popen.call_args.kwargs['env'])
                host._stop()

    def test_device_failure_replays_once_and_stays_on_cpu(self):
        host.configure('cuda')
        host._cache['partial'] = object()
        with patch.object(host, '_exchange', side_effect=[
                host._CudaFailure('CUDA_ERROR_OUT_OF_MEMORY'), {}, {}]) as send:
            with self.assertLogs(host.LOG, level='WARNING'):
                host._request('photo', '', {'春':np.zeros((96,96), 'u1')})
            self.assertFalse(host._cache)
            self.assertEqual(send.call_args_list[0].args[0], send.call_args_list[1].args[0])
            host._request('photo', '', {'夏':np.zeros((96,96), 'u1')})
            self.assertEqual([c.args[2] for c in send.call_args_list], [True, False, False])
        info = host.backend_status()
        self.assertEqual(info['active'], 'cpu')
        self.assertIn('OUT_OF_MEMORY', info['reason'])
        host.configure('cuda')
        self.assertEqual(host.backend_status()['active'], 'pending')

    def test_no_silent_fallback_for_model_errors(self):
        host.configure('cuda')
        with patch.object(host,'_exchange',side_effect=ValueError('参考数据无效')) as send:
            with self.assertRaisesRegex(ValueError, '参考数据无效'):
                host._request('ipad', '夏', {})
            self.assertEqual(send.call_count, 1)
            self.assertFalse(host.backend_status()['reason'])

    def test_failure_on_later_batch_replays_earlier_gpu_tiles(self):
        host.configure('cuda')
        from tests.r4_samples import synthetic_alphabet
        synthetic_alphabet(self)
        self.enterContext(patch.object(ink_release, 'manifest', return_value={}))
        chars = ''.join(sorted(ink_r4_refs.alphabet())[:35])
        calls = []
        def serve(raw, text, cuda):
            calls.append((len(text), cuda))
            if len(calls) == 2:
                raise host._CudaFailure('故障演练')
            return {c:np.full((384,384), 7 if cuda else 9, 'u1') for c in text}
        with patch.object(host, '_exchange', side_effect=serve), \
                patch.object(ink_r4_refs, 'stamp', return_value=()), \
                patch.object(ink_r4_refs, 'load', return_value=('digest', {})), \
                self.assertLogs(host.LOG, level='WARNING'):
            values = host.images(Path('example'), 'inkr4-ipad', chars)
        self.assertEqual(calls, [(32,True),(3,True),(3,False),(32,False)])
        self.assertEqual(set(values), set(chars))
        self.assertTrue(all(np.all(a == 9) for a in values.values()))
        self.assertTrue(all(not a.flags.writeable for a in host._cache.values()))

    def test_gpu_packet_and_status(self):
        host.configure('cuda')
        info = dict(name='device', calls={'joins':2}, workspace=8192)
        mask = np.full((384, 384), 10, 'u1')
        raw = io.BytesIO()
        np.savez(raw, counts=[1,2,3], cuda=json.dumps(info), 春=mask)
        payload = raw.getvalue()
        child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(struct.pack('<I',len(payload))+payload))
        child.poll.return_value = None
        with patch.object(host,'_process',child):
            np.testing.assert_array_equal(host._exchange(b'data','春',True)['春'], mask)
        view = host.backend_status()
        self.assertEqual(view['active'], 'cuda')
        self.assertEqual(view['workspace'], 8192)
        view['calls']['joins'] = 0
        self.assertEqual(host.backend_status()['calls']['joins'], 2)

    def test_missing_cuda_driver_and_bad_ptx_packets(self):
        for reason in ('CUDA_ERROR_NO_DEVICE', 'GPU 组件校验失败 kernels.ptx.zlib'):
            raw = io.BytesIO()
            np.savez(raw, gpu_error=reason)
            payload = raw.getvalue()
            child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(struct.pack('<I',len(payload))+payload))
            child.poll.return_value = None
            with patch.object(host,'_process',child), self.assertRaisesRegex(host._CudaFailure, reason):
                host._exchange(b'data','春',True)

    def test_pinned_resources(self):
        base = Path(__file__).resolve().parents[1]
        worker = (base/'handwriting/render/ink_r4_worker.py').read_text('utf8')
        for name in ('backend.py','kernels.ptx.zlib'):
            data = (base/'r4_cuda'/name).read_bytes()
            if name.endswith('.py'):
                data = data.replace(b'\r\n',b'\n')
            self.assertIn(sha256(data).hexdigest(), worker)

    def test_unavailable_gpu_keeps_loaded_cpu_worker(self):
        host.configure('cuda')
        def packet(**data):
            raw = io.BytesIO()
            np.savez(raw, counts=[1, 2, 3], **data)
            return struct.pack('<I', raw.tell()) + raw.getvalue()
        startup = packet(cuda=json.dumps(dict(unavailable='未安装 CUDA 驱动')))
        child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(startup+packet()))
        child.poll.return_value = None
        with patch.object(host, '_process', child):
            with self.assertLogs(host.LOG, level='WARNING'):
                host._request('photo', '', {'春':np.zeros((96,96), 'u1')})
            self.assertEqual(host.backend_status()['active'], 'cpu')
            self.assertIn('驱动', host.backend_status()['reason'])
            host._request('photo', '', {'春':np.zeros((96,96), 'u1')})
            self.assertIs(host._process, child)

    @unittest.skipUnless(os.environ.get('R4_GPU_TEST')=='1', '需启用本机 R4 推理实测')
    def test_real_worker_rejects_unpinned_device_program(self):
        self.prepare_examples()
        mode = 'inkr4-photo'
        path = ink_release.require_personal(profiles.current, mode)
        _, data = ink_r4_refs.load(path, mode, ink_r4_refs.stamp(path))
        text = next(c for c in sorted(ink_r4_refs.alphabet()) if c not in data)
        expected = host.images(path, mode, text)[text]
        host.configure('cuda')
        launch = subprocess.Popen
        with TemporaryDirectory() as tmp:
            # Supply a private test launcher with an invalid expected hash.
            # Never rename or change files in the running installation.
            test = Path(tmp)/'fault_worker.py'
            source = (ink_release.BASE/'handwriting/render/ink_r4_worker.py').read_text('utf8')
            test.write_text(source.replace("GPU_PTX = '", "GPU_PTX = 'bad-"), 'utf8')
            def substitute(args, **kw):
                self.assertEqual(args[-1], '--cuda')
                return launch([*args[:-2],str(test),'--cuda'], **kw)
            with patch.object(host.subprocess,'Popen',substitute), self.assertLogs(host.LOG,level='WARNING'):
                actual = host.images(path, mode, text)[text]
            self.assertIn('校验失败', host.backend_status()['reason'])
            worker = host._process
            host._cache.clear()
            again = host.images(path, mode, text)[text]
            self.assertIs(host._process, worker)
            np.testing.assert_array_equal(expected, actual)
            np.testing.assert_array_equal(expected, again)
            host._shutdown()

    @unittest.skipUnless(os.environ.get('R4_GPU_TEST')=='1', '需启用本机 R4 GPU 实测')
    def test_real_driver_failure_restarts_as_cpu(self):
        self.prepare_examples()
        # Inject the driver return code in a temporary GPU launcher, after
        # initialization. No memory is exhausted and CPU replay is unaltered.
        mode = 'inkr4-photo'
        path = ink_release.require_personal(profiles.current, mode)
        _, data = ink_r4_refs.load(path, mode, ink_r4_refs.stamp(path))
        text = next(c for c in sorted(ink_r4_refs.alphabet()) if c not in data)
        expected = host.images(path, mode, text)[text]
        launch = subprocess.Popen
        host.configure('cuda')
        with TemporaryDirectory() as tmp:
            test = Path(tmp)/'device_error_worker.py'
            source = (ink_release.BASE/'handwriting/render/ink_r4_worker.py').read_text('utf8')
            before = 'prediction = model.predict(c, context)'
            fault = 'ops.gpu.check(2, ops.gpu.launch, ())  # injected CUDA_ERROR_OUT_OF_MEMORY'
            self.assertEqual(source.count(before), 1)
            test.write_text(source.replace(before, fault), 'utf8')
            launches = []
            def substitute(args, **kw):
                cuda = args[-1] == '--cuda'
                launches.append(cuda)
                if cuda:
                    args = [*args[:-2], str(test), '--cuda']
                return launch(args, **kw)
            with patch.object(host.subprocess,'Popen',substitute), self.assertLogs(host.LOG,level='WARNING'):
                actual = host.images(path, mode, text)[text]
            self.assertEqual(launches, [True, False])
            self.assertIn('CUDA_ERROR_OUT_OF_MEMORY', host.backend_status()['reason'])
            np.testing.assert_array_equal(actual, expected)
            host._shutdown()

    @unittest.skipUnless(os.environ.get('R4_GPU_TEST')=='1', '需启用本机 R4 GPU 实测')
    def test_same_glyphs_on_real_gpu(self):
        self.prepare_examples()
        p = profiles.current
        for mode in ink_release.OFFICIAL:
            path = ink_release.require_personal(p, mode)
            _, data = ink_r4_refs.load(path, mode, ink_r4_refs.stamp(path))
            held = next(iter(data))
            novel = ''.join(c for c in '汉永春风江海山河纸墨明月' if c not in data)[:3]
            text = held + novel + held
            host.configure('cpu')
            cpu = host.images(path, mode, text)
            host.configure('cuda')
            gpu = host.images(path, mode, text)
            status = host.backend_status()
            self.assertEqual(status['active'], 'cuda', status['reason'])
            self.assertGreater(status['calls']['joins'], 0)
            self.assertGreater(status['calls']['observations'], 0)
            self.assertEqual(cpu.keys(), gpu.keys())
            for c in cpu:
                np.testing.assert_array_equal(cpu[c], gpu[c])
            self.assertIs(host.images(path, mode, held)[held], gpu[held])


if __name__ == '__main__':
    unittest.main()
