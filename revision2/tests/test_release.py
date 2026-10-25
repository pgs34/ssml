"""Portable-path and publication regression checks with synthetic data only."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import run as runner
from src.datasets.revision import loaders
from src.paths import data_root

class ReleaseTests(unittest.TestCase):
    def test_registered_configs_and_teacher_dependencies(self):
        records = runner.jobs()
        self.assertEqual(len(records), 406)
        for row in records:
            config = json.loads((runner.ROOT / row['config']).read_text())
            runner.validate_config(config)
            if config['dataset'] == 'darcy':
                self.assertEqual(config['data_protocol'], 'raw_fixed_official_files_first800_train_first200_test_v1')

    def test_fixed_darcy_paths_and_partition_independent_of_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = {'protocol': 'raw_fixed_official_files_first800_train_first200_test_v1',
                        'files': {}, 'normalization': 'synthetic fixture', 'identical_selected_input_overlap': 0}
            for split, offset in [('train', 0), ('test', 100)]:
                path = root / 'darcy' / (split + '.pt')
                path.parent.mkdir(exist_ok=True)
                values = torch.arange(16).reshape(4, 2, 2).float() + offset
                torch.save({'x': values, 'y': values + 1}, path)
                manifest['files'][split] = {'path': 'darcy/' + path.name,
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'selected_indices': [0, 1]}
            reference = root / 'reference'
            reference.mkdir()
            (reference / 'data_protocol.json').write_text(json.dumps(manifest))
            config = {'dataset': 'darcy', 'seed': 0, 'data_protocol': manifest['protocol']}
            with patch('src.datasets.revision.WORKSPACE_ROOT', root), patch.dict('os.environ', {'SSML_R2_DATA_ROOT': str(root)}):
                train, _, test, meta = loaders(config)
                other, _, other_test, _ = loaders({**config, 'seed': 4})
                torch.testing.assert_close(train.dataset.tensors[0], other.dataset.tensors[0])
                torch.testing.assert_close(test.dataset.tensors[0], other_test.dataset.tensors[0])
                self.assertEqual(train.dataset.tensors[0].shape, (2, 1, 2, 2))
                self.assertFalse(meta['partition_depends_on_seed'])
                self.assertEqual(test.dataset.tensors[0][0, 0, 0, 0].item(), 100.)
                path.write_bytes(path.read_bytes() + b'changed')
                with self.assertRaisesRegex(RuntimeError, 'source file changed'):
                    loaders(config)

    def test_cifar_data_root_uses_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.zeros(2, 1)))
            with patch.dict('os.environ', {'SSML_R2_DATA_ROOT': str(root)}), patch('src.datasets.cifar.get_cifar_dataloaders', return_value=(fake, fake)) as call:
                loaders({'dataset': 'cifar100', 'seed': 0})
                self.assertEqual(call.call_args.kwargs['root_dir'], str(root / 'cifar100'))
                self.assertFalse(call.call_args.kwargs['download'])
                loaders({'dataset': 'cifar10', 'seed': 1})
                self.assertEqual(call.call_args.kwargs['root_dir'], str(root))

    def test_launch_refuses_existing_output(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT) as temporary:
            root = Path(temporary)
            config = root / 'config.json'
            config.write_text(json.dumps({'job_id': 'test', 'method': 'solo', 'dataset': 'burgers', 'models': ['FNO'], 'epochs': 1}))
            (root / 'runs' / 'test').mkdir(parents=True)
            args = argparse.Namespace(job=None, config=str(config), run_id='test', resume=False, dry_run=False, stop_after_epoch=None)
            with patch.object(runner, 'ROOT', root), self.assertRaises(FileExistsError):
                runner.launch(args)

    def test_kernel_hashes_match_original_engine(self):
        manifest = json.loads((runner.ROOT / 'source_provenance.json').read_text())
        for relative, record in manifest['copied_files'].items():
            if relative.startswith('src/trainers/') or relative.startswith('src/models/'):
                self.assertFalse(record['modified_for_release'], relative)
                self.assertEqual(runner.sha256(runner.ROOT / relative), record['source_sha256'])

if __name__ == '__main__':
    unittest.main()
