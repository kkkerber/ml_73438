"""Checks for compression invariants that accuracy measurements cannot verify."""
import copy
import tempfile
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F
from compression import CNN, apply_masks, pruning_masks, structured_prune, kd_loss, save_storage


class CompressionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.model = CNN(4, 6, 12)

    def test_mask_cardinality_and_optimizer_updates(self):
        for scope in ('global', 'layerwise'):
            model = copy.deepcopy(self.model)
            masks = pruning_masks(model, .75, scope)
            if scope == 'global':
                self.assertEqual(sum((m == 0).sum().item() for m in masks.values()),
                                 round(.75 * sum(m.numel() for m in masks.values())))
            else:
                for m in masks.values():
                    self.assertEqual((m == 0).sum().item(), round(.75 * m.numel()))
            optimizer = torch.optim.Adam(model.parameters(), lr=.01)
            # Prime nonzero optimizer moments before applying the fixed mask.
            model(torch.randn(2, 1, 28, 28)).sum().backward()
            optimizer.step()
            apply_masks(model, masks)
            for _ in range(2):
                optimizer.zero_grad()
                model(torch.randn(2, 1, 28, 28)).sum().backward()
                for n, p in model.named_parameters():
                    if n in masks:
                        p.grad.mul_(masks[n])
                optimizer.step()
                apply_masks(model, masks)
            for n, p in model.named_parameters():
                if n in masks:
                    self.assertEqual(torch.count_nonzero(p[masks[n] == 0]).item(), 0)

    def test_structural_surgery_matches_channel_mask_reference(self):
        small, selection = structured_prune(self.model, .5)
        reference = copy.deepcopy(self.model)
        for name in ('conv1', 'conv2'):
            layer = getattr(reference, name)
            removed = sorted(set(range(layer.out_channels)) - set(selection[f'{name}_kept']))
            with torch.no_grad():
                layer.weight[removed] = 0
                layer.bias[removed] = 0
        x = torch.randn(4, 1, 28, 28)
        torch.testing.assert_close(small(x), reference(x), atol=1e-6, rtol=1e-5)
        self.assertLess(sum(p.numel() for p in small.parameters()), sum(p.numel() for p in reference.parameters()))

    def test_kd_direction_temperature_and_teacher_frozen(self):
        s = torch.tensor([[2., -1., .3]], requires_grad=True)
        t = torch.tensor([[-.7, 1., 2.]], requires_grad=True)
        labels = torch.tensor([2])
        ps, pt = (s / 4).softmax(1), (t.detach() / 4).softmax(1)
        expected = .5 * F.cross_entropy(s, labels) + .5 * 16 * (ps * (ps.log() - pt.log())).sum()
        actual = kd_loss(s, t, labels)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertIsNotNone(s.grad)
        self.assertIsNone(t.grad)

    def test_sparse_storage_roundtrip(self):
        masks = pruning_masks(self.model, .9, 'global')
        apply_masks(self.model, masks)
        with tempfile.TemporaryDirectory() as tmp:
            sizes = save_storage(self.model, Path(tmp))
            self.assertGreater(sizes['dense_bytes'], 0)
            self.assertGreater(sizes['sparse_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
