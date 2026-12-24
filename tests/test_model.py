import unittest
from dataclasses import replace

from configs.config import MODEL_CONFIG, RUN_DIR
from data_preprocessing.ingredient_text import ingredient_name, quantity_present

try:
    import torch
except ImportError:
    torch = None


class BasicTests(unittest.TestCase):
    def test_default_checkpoint_folder(self):
        self.assertEqual(RUN_DIR.name, "recipe_slm_v3_finetune")

    def test_quantities_and_ingredient_states(self):
        self.assertTrue(quantity_present("1/2 cup tomato"))
        self.assertFalse(quantity_present("tomato sauce"))
        self.assertEqual(ingredient_name("2 medium tomatoes"), "tomato")
        self.assertNotEqual(ingredient_name("tomato"), ingredient_name("tomato sauce"))


@unittest.skipIf(torch is None, "PyTorch not installed")
class ModelTests(unittest.TestCase):
    def test_ingredient_permutation(self):
        from model.transformer import RecipeTransformer

        torch.manual_seed(42)
        config = replace(MODEL_CONFIG, vocab_size=32, d_model=32, num_heads=4,
                         num_encoder_layers=2, num_decoder_layers=2, d_ff=64,
                         max_src_len=16, max_tgt_len=16, dropout=0.0)
        model = RecipeTransformer(config).eval()
        a = torch.tensor([[2, 8, 9, 4, 10, 3]])
        b = torch.tensor([[2, 10, 4, 8, 9, 3]])
        a_pos = torch.tensor([[-1, 0, 1, -1, 0, -1]])
        b_pos = torch.tensor([[-1, 0, -1, 0, 1, -1]])
        a_groups = torch.tensor([[-1, 0, 0, -1, 1, -1]])
        b_groups = torch.tensor([[-1, 0, -1, 1, 1, -1]])
        decoder = torch.tensor([[2, 5, 11]])
        with torch.no_grad():
            result_a = model(a, a_pos, a_groups, decoder)
            result_b = model(b, b_pos, b_groups, decoder)
        self.assertEqual(tuple(result_a.shape), (1, 3, config.vocab_size))
        torch.testing.assert_close(result_a, result_b, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
