import torch
import torch.nn as nn


class DecoderRNN(nn.Module):
    """
    LSTM Decoder for Image Captioning.
    """

    def __init__(
        self,
        embed_size,
        hidden_size,
        vocab_size,
        num_layers,
        dropout=0.5
    ):
        super().__init__()

        # Word embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            embed_size
        )

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # Fully connected output layer
        self.linear = nn.Linear(
            hidden_size,
            vocab_size
        )

    def forward(self, features, captions):
        """
        Forward pass.

        Args:
            features: Image features from the encoder
                      Shape -> (batch_size, embed_size)

            captions: Caption tensor
                      Shape -> (batch_size, seq_length)

        Returns:
            outputs: Predicted vocabulary scores
                     Shape -> (batch_size, seq_length, vocab_size)
        """

        # Convert word IDs into embedding vectors
        embeddings = self.embedding(captions)

        # Apply dropout
        embeddings = self.dropout(embeddings)

        # Add image feature as the first input token
        features = features.unsqueeze(1)

        inputs = torch.cat(
            (features, embeddings[:, :-1, :]),
            dim=1
        )

        # Pass through LSTM
        hiddens, _ = self.lstm(inputs)

        # Predict next word
        outputs = self.linear(hiddens)

        return outputs

    def generate_caption(
        self,
        features,
        vocab,
        max_length=20
    ):
        """
        Generate a caption during inference.
        """

        generated_caption = []

        hidden = None

        inputs = features.unsqueeze(1)

        for _ in range(max_length):

            hiddens, hidden = self.lstm(inputs, hidden)

            outputs = self.linear(hiddens.squeeze(1))

            predicted = outputs.argmax(1)

            word = vocab.itos[predicted.item()]

            generated_caption.append(word)

            if word == "<EOS>":
                break

            inputs = self.embedding(predicted)

            inputs = inputs.unsqueeze(1)

        return generated_caption

    @torch.no_grad()
    def generate_captions(
        self,
        features,
        vocab,
        num_captions=5,
        beam_width=5,
        max_length=20,
        diversity_penalty=0.8,
    ):
        """Generate distinct caption candidates with diversity-aware beam search."""
        if features.size(0) != 1:
            raise ValueError("Beam search expects features for exactly one image.")
        if num_captions < 1 or beam_width < 1 or max_length < 1:
            raise ValueError("Caption count, beam width, and max length must be positive.")

        eos_id = vocab.stoi.get("<EOS>")
        if eos_id is None:
            raise ValueError("The vocabulary must contain an <EOS> token.")
        sos_id = vocab.stoi.get("<SOS>")

        blocked_ids = {
            vocab.stoi[token]
            for token in ("<PAD>", "<UNK>")
            if token in vocab.stoi
        }
        beams = [((), None, features.unsqueeze(1), 0.0)]
        completed = []

        def first_caption_token(token_ids):
            if not token_ids:
                return None
            if sos_id is not None and token_ids[0] == sos_id:
                return token_ids[1] if len(token_ids) > 1 else sos_id
            return token_ids[0]

        def normalized_score(candidate):
            token_ids, score = candidate
            length = len(token_ids) - (token_ids[-1] == eos_id)
            length_penalty = ((5 + max(length, 1)) / 6) ** 0.7
            return score / length_penalty

        for _ in range(max_length):
            candidates = []

            for token_ids, hidden, inputs, score in beams:
                outputs, next_hidden = self.lstm(inputs, hidden)
                logits = self.linear(outputs[:, -1, :]).squeeze(0)
                log_probs = torch.log_softmax(logits, dim=-1)

                tokens_to_block = set(blocked_ids)
                if token_ids and sos_id is not None:
                    tokens_to_block.add(sos_id)
                for token_id in tokens_to_block:
                    if token_id < log_probs.numel():
                        log_probs[token_id] = float("-inf")

                if not token_ids and sos_id is not None:
                    next_scores = log_probs[sos_id].unsqueeze(0)
                    next_tokens = torch.tensor(
                        [sos_id],
                        dtype=torch.long,
                        device=features.device,
                    )
                else:
                    candidate_count = min(beam_width * 2, log_probs.numel())
                    next_scores, next_tokens = torch.topk(
                        log_probs,
                        candidate_count,
                    )

                for token_score, next_token in zip(
                    next_scores.tolist(),
                    next_tokens.tolist(),
                ):
                    new_token_ids = token_ids + (next_token,)
                    new_score = score + token_score

                    if next_token == eos_id:
                        completed.append((new_token_ids, new_score))
                        continue

                    token_tensor = torch.tensor(
                        [next_token],
                        dtype=torch.long,
                        device=features.device,
                    )
                    next_input = self.embedding(token_tensor).unsqueeze(1)
                    candidates.append(
                        (
                            new_token_ids,
                            next_hidden,
                            next_input,
                            new_score,
                            next_token,
                        )
                    )

            completed.sort(key=normalized_score, reverse=True)
            diverse_completed = []
            completed_first_tokens = set()
            for candidate in completed:
                first_token_id = first_caption_token(candidate[0])
                if first_token_id not in completed_first_tokens:
                    diverse_completed.append(candidate)
                    completed_first_tokens.add(first_token_id)
                if len(diverse_completed) == beam_width:
                    break
            completed = diverse_completed

            if not candidates:
                beams = []
                break

            candidates.sort(key=lambda candidate: candidate[3], reverse=True)
            selected = []
            selected_first_tokens = set()
            for candidate in candidates:
                first_token_id = first_caption_token(candidate[0])
                if first_token_id not in selected_first_tokens:
                    selected.append(candidate[:4])
                    selected_first_tokens.add(first_token_id)
                if len(selected) == beam_width:
                    break
            beams = selected

            if not beams:
                break

        final_candidates = completed + [
            (token_ids, score)
            for token_ids, _, _, score in beams
        ]
        final_candidates.sort(key=normalized_score, reverse=True)

        special_tokens = {"<PAD>", "<SOS>", "<EOS>", "<UNK>"}
        decoded_candidates = []
        seen = set()
        for token_ids, score in final_candidates:
            words = []
            for token_id in token_ids:
                if token_id == eos_id:
                    break
                word = vocab.itos.get(token_id, "<UNK>")
                if word not in special_tokens:
                    words.append(word)

            caption = " ".join(words).strip()
            normalized_caption = " ".join(caption.casefold().split())
            if normalized_caption and normalized_caption not in seen:
                decoded_candidates.append(
                    (
                        caption,
                        normalized_score((token_ids, score)),
                        first_caption_token(token_ids),
                    )
                )
                seen.add(normalized_caption)

        captions = []
        selected_features = []
        selected_first_tokens = set()
        while decoded_candidates and len(captions) < min(num_captions, beam_width):
            def adjusted_score(candidate):
                caption, score, first_token_id = candidate
                words = caption.casefold().split()
                features = set(words)
                features.update(
                    f"{first} {second}"
                    for first, second in zip(words, words[1:])
                )
                similarity = 0.0
                for selected in selected_features:
                    union = features | selected
                    if union:
                        similarity = max(
                            similarity,
                            len(features & selected) / len(union),
                        )
                return (
                    score
                    - diversity_penalty * similarity
                )

            distinct_first_token_indices = [
                index
                for index, candidate in enumerate(decoded_candidates)
                if candidate[2] not in selected_first_tokens
            ]
            if not distinct_first_token_indices:
                break
            best_index = max(
                distinct_first_token_indices,
                key=lambda index: adjusted_score(decoded_candidates[index]),
            )
            caption, _, first_token_id = decoded_candidates.pop(best_index)
            words = caption.casefold().split()
            features = set(words)
            features.update(
                f"{first} {second}"
                for first, second in zip(words, words[1:])
            )
            selected_features.append(features)
            selected_first_tokens.add(first_token_id)
            captions.append(caption)

        return captions