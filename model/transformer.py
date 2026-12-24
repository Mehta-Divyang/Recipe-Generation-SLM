import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import MODEL_CONFIG

from model.embeddings import (
    TokenEmbedding,
    PositionalEncoding
)

from model.layers import (
    LayerNorm,
    EncoderBlock,
    DecoderBlock
)


class Encoder(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.local_encoder_layers = (
            config.local_encoder_layers
        )

        self.layers = nn.ModuleList([

            EncoderBlock(
                d_model=config.d_model,
                num_heads=config.num_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
                eps=config.layer_norm_eps
            )

            for _ in range(
                config.num_encoder_layers
            )
        ])

        self.final_norm = LayerNorm(
            config.d_model,
            config.layer_norm_eps
        )

    def forward(
        self,
        x,
        local_mask,
        global_mask
    ):

        for index, layer in enumerate(self.layers):

            if index < self.local_encoder_layers:

                mask = local_mask

            else:

                mask = global_mask

            x = layer(
                x,
                mask
            )

        return self.final_norm(x)


class Decoder(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.layers = nn.ModuleList([

            DecoderBlock(
                d_model=config.d_model,
                num_heads=config.num_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
                eps=config.layer_norm_eps
            )

            for _ in range(
                config.num_decoder_layers
            )
        ])

        self.final_norm = LayerNorm(
            config.d_model,
            config.layer_norm_eps
        )

    def forward(
        self,
        x,
        encoder_memory,
        self_mask,
        cross_mask
    ):

        for layer in self.layers:

            x = layer(
                x,
                encoder_memory,
                self_mask,
                cross_mask
            )

        return self.final_norm(x)


class RecipeTransformer(nn.Module):

    def __init__(self, config=MODEL_CONFIG):
        super().__init__()

        self.config = config

        self.token_embedding = TokenEmbedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            pad_id=config.pad_id
        )

        self.encoder_position = PositionalEncoding(
            d_model=config.d_model,
            max_len=config.max_src_len,
            dropout=config.dropout
        )

        self.decoder_position = PositionalEncoding(
            d_model=config.d_model,
            max_len=config.max_tgt_len,
            dropout=config.dropout
        )

        self.encoder = Encoder(config)

        self.decoder = Decoder(config)

        self.apply(self.initialize_weights)

    @staticmethod
    def initialize_weights(module):

        if isinstance(module, nn.Linear):

            nn.init.xavier_uniform_(
                module.weight
            )

            if module.bias is not None:

                nn.init.zeros_(
                    module.bias
                )

    def create_global_mask(self, source_ids):

        valid_tokens = (
            source_ids != self.config.pad_id
        )

        return valid_tokens[:, None, None, :]

    def create_local_mask(
        self,
        source_ids,
        ingredient_group_ids
    ):

        sequence_length = source_ids.size(1)

        valid_tokens = (
            source_ids != self.config.pad_id
        )

        query_groups = (
            ingredient_group_ids.unsqueeze(2)
        )

        key_groups = (
            ingredient_group_ids.unsqueeze(1)
        )

        same_ingredient = (
            query_groups == key_groups
        ) & (
            query_groups >= 0
        )

        diagonal = torch.eye(
            sequence_length,
            dtype=torch.bool,
            device=source_ids.device
        ).unsqueeze(0)

        local_mask = (
            same_ingredient | diagonal
        )

        local_mask = (
            local_mask
            & valid_tokens.unsqueeze(1)
        )

        padding_query_rows = (
            ~valid_tokens.unsqueeze(2)
        )

        safe_padding_mask = (
            padding_query_rows
            & valid_tokens.unsqueeze(1)
        )

        local_mask = (
            local_mask | safe_padding_mask
        )

        return local_mask.unsqueeze(1)

    def create_decoder_mask(
        self,
        decoder_input_ids
    ):

        sequence_length = (
            decoder_input_ids.size(1)
        )

        causal_mask = torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
            device=decoder_input_ids.device
        ).tril()

        valid_tokens = (
            decoder_input_ids
            != self.config.pad_id
        )

        padding_mask = (
            valid_tokens[:, None, None, :]
        )

        return (
            causal_mask[None, None, :, :]
            & padding_mask
        )

    def encode(
        self,
        source_ids,
        local_position_ids,
        ingredient_group_ids
    ):

        global_mask = self.create_global_mask(
            source_ids
        )

        local_mask = self.create_local_mask(
            source_ids,
            ingredient_group_ids
        )

        x = self.token_embedding(
            source_ids
        )

        x = self.encoder_position(
            x,
            local_position_ids
        )

        encoder_memory = self.encoder(
            x,
            local_mask,
            global_mask
        )

        valid_tokens = (
            source_ids != self.config.pad_id
        )

        encoder_memory = encoder_memory.masked_fill(
            ~valid_tokens.unsqueeze(-1),
            0.0
        )

        return encoder_memory, global_mask

    def decode(
        self,
        decoder_input_ids,
        encoder_memory,
        encoder_mask
    ):

        decoder_mask = self.create_decoder_mask(
            decoder_input_ids
        )

        x = self.token_embedding(
            decoder_input_ids
        )

        x = self.decoder_position(x)

        decoder_output = self.decoder(
            x,
            encoder_memory,
            decoder_mask,
            encoder_mask
        )

        logits = F.linear(
            decoder_output,
            self.token_embedding.weight
        )

        return logits

    def prepare_cross_cache(self, encoder_memory):
        return [
            layer.cross_attention.project_kv(
                encoder_memory, encoder_memory
            )
            for layer in self.decoder.layers
        ]

    def decode_step(
        self, decoder_input_ids, cross_cache, encoder_mask, previous=None
    ):
        if self.training:
            raise RuntimeError("Cached decoding requires eval mode")

        # Preserve the original positional encoding implementation.
        # Only the last position enters the Transformer decoder.
        x = self.decoder_position(
            self.token_embedding(decoder_input_ids)
        )[:, -1:, :]

        batch_size = x.size(0)
        mask = encoder_mask.expand(batch_size, -1, -1, -1)
        current = []

        for index, layer in enumerate(self.decoder.layers):
            key, value = cross_cache[index]
            cross_kv = (
                key.expand(batch_size, -1, -1, -1),
                value.expand(batch_size, -1, -1, -1)
            )
            old = None if previous is None else previous[index]
            x, layer_cache = layer.forward_step(
                x, cross_kv, mask, old
            )
            current.append(layer_cache)

        logits = F.linear(
            self.decoder.final_norm(x), self.token_embedding.weight
        )
        return logits, current

    def forward(
        self,
        source_ids,
        local_position_ids,
        ingredient_group_ids,
        decoder_input_ids
    ):

        encoder_memory, encoder_mask = self.encode(
            source_ids,
            local_position_ids,
            ingredient_group_ids
        )

        return self.decode(
            decoder_input_ids,
            encoder_memory,
            encoder_mask
        )

    def count_parameters(self):

        return sum(
            parameter.numel()

            for parameter in self.parameters()

            if parameter.requires_grad
        )


def main():

    from tokenizer.recipe_tokenizer import (
        RecipeTokenizer
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    tokenizer = RecipeTokenizer()

    model = RecipeTransformer().to(device)

    model.eval()

    def prepare_source(ingredients):

        source = tokenizer.encode_source(
            ingredients
        )

        return {
            key: torch.tensor(
                [value],
                dtype=torch.long,
                device=device
            )

            for key, value in source.items()
        }

    source_a = prepare_source([
        "chicken",
        "black pepper",
        "olive oil"
    ])

    source_b = prepare_source([
        "olive oil",
        "chicken",
        "black pepper"
    ])

    target_ids = tokenizer.encode_target(
        "grilled chicken",
        [
            "mix the ingredients.",
            "grill the chicken until thoroughly cooked."
        ],
        ["chicken", "black pepper", "olive oil"]
    )

    decoder_input_ids = torch.tensor(
        [target_ids[:-1]],
        dtype=torch.long,
        device=device
    )

    with torch.inference_mode():

        logits_a = model(
            **source_a,
            decoder_input_ids=decoder_input_ids
        )

        logits_b = model(
            **source_b,
            decoder_input_ids=decoder_input_ids
        )

        difference = (
            logits_a - logits_b
        ).abs().max().item()

        torch.testing.assert_close(
            logits_a,
            logits_b,
            rtol=1e-4,
            atol=1e-4
        )

        modified_decoder = (
            decoder_input_ids.clone()
        )

        modified_decoder[0, -1] = (
            tokenizer.encode_text("salt")[0]
        )

        modified_logits = model(
            **source_a,
            decoder_input_ids=modified_decoder
        )

        torch.testing.assert_close(
            logits_a[:, :-1],
            modified_logits[:, :-1],
            rtol=1e-4,
            atol=1e-4
        )

    print(f"Device: {device}")

    print(
        f"Trainable parameters: "
        f"{model.count_parameters():,}"
    )

    print(
        f"Source shape: "
        f"{tuple(source_a['source_ids'].shape)}"
    )

    print(
        f"Decoder input shape: "
        f"{tuple(decoder_input_ids.shape)}"
    )

    print(
        f"Output logits shape: "
        f"{tuple(logits_a.shape)}"
    )

    print(
        f"Ingredient permutation difference: "
        f"{difference:.8f}"
    )


if __name__ == "__main__":
    main()