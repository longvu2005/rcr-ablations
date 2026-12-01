"""Pool composed text and aligned person evidence separately for each Subject."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, fields, replace
from typing import Self

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rcr.proposed.matching import PersonMatching
from rcr.proposed.nn.model import QueryEncoding, RCRModel
from rcr.proposed.nn.reasoning import FineReasoner

# Carry the mention mask through the pinned score_context call to its reasoner.
_subject_mentions: ContextVar[Tensor] = ContextVar("simple_context_subject_mentions")


@dataclass
class SimpleContextQuery(QueryEncoding):
    mentions: Tensor  # [B,S,L], valid composed text positions per Subject

    def _map_rows(self, transform: Callable[[Tensor], Tensor]) -> Self:
        updates = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                updates[field.name] = transform(value)
        return replace(self, **updates)

    def select(self, index: int) -> Self:
        return self._map_rows(lambda value: value[index : index + 1])

    def index_select(self, indices: Tensor) -> Self:
        return self._map_rows(lambda value: value.index_select(0, indices))

    def repeat_candidates(self, count: int) -> Self:
        if count < 1:
            raise ValueError("candidate count must be positive")

        def repeat(value: Tensor) -> Tensor:
            expanded = value[:, None].expand(-1, count, *value.shape[1:])
            return expanded.reshape(value.shape[0] * count, *value.shape[1:])

        return self._map_rows(repeat)


def _masked_mean(tokens: Tensor, valid: Tensor) -> Tensor:
    total = tokens.masked_fill(~valid[..., None], 0).sum(dim=-2)
    return total / valid.sum(dim=-1, keepdim=True).clamp_min(1)


class SimpleContextReasoner(nn.Module):
    """Score the composed CLS and the ordered text/person pools with one MLP."""

    def __init__(self, original: FineReasoner, dim: int, max_subjects: int) -> None:
        super().__init__()
        self.max_subjects = max_subjects
        self.norm_cross = original.norm_cross
        self.dropout = original.dropout
        self.score = nn.Sequential(
            nn.Linear((1 + 2 * max_subjects) * dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

    def forward(
        self,
        query: Tensor,
        target: Tensor,
        target_mask: Tensor,
        query_mask: Tensor,
        query_key_bias: Tensor | None = None,
        *,
        aligned_offset: int,
        aligned_boxes: Tensor | None = None,
        matched_mask: Tensor | None = None,
    ) -> Tensor:
        mentions = _subject_mentions.get()
        subject_count = mentions.shape[1]
        if subject_count > self.max_subjects:
            raise ValueError("query exceeds the model's Subject slot capacity")

        conditions = _masked_mean(query[:, None, 1:aligned_offset], mentions)

        selected = target_mask & query_mask[:, aligned_offset:]
        people = query[:, aligned_offset:].masked_fill(~selected[..., None], 0)
        # Match FineReasoner's residual injection and dropout shape for selected
        # people, including those carrying the upstream null_person target.
        target = target.masked_fill(~selected[..., None], 0)
        update = torch.cat((torch.zeros_like(query[:, :aligned_offset]), target), dim=1)
        injected = self.norm_cross(people + self.dropout(update)[:, aligned_offset:])
        person_shape = (subject_count, target.shape[1] // subject_count)
        pooled_people = _masked_mean(
            injected.unflatten(1, person_shape), selected.unflatten(1, person_shape)
        )

        slots = torch.cat((conditions, pooled_people), dim=-1)
        slots = F.pad(slots, (0, 0, 0, self.max_subjects - subject_count))
        features = torch.cat((query[:, 0], slots.flatten(1)), dim=-1)
        return self.score(features).squeeze(-1)


class SimpleContext(RCRModel):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        role = self.composition.role
        # Match the initialization and subsequent RNG of all shared modules.
        with torch.random.fork_rng(devices=[]):
            self.reasoner = SimpleContextReasoner(
                self.reasoner, role.embedding_dim, role.num_embeddings
            )

    def encode_query(
        self,
        query_scene: Tensor,
        query_persons: Tensor,
        query_boxes: Tensor,
        selections: Tensor,
        change: Tensor,
        subject_pos: Tensor,
        patch_hw: tuple[int, int],
        selection_mask: Tensor | None = None,
        change_mask: Tensor | None = None,
        query_person_mask: Tensor | None = None,
        subject_mask: Tensor | None = None,
        subject_token_mask: Tensor | None = None,
        subject_ids: Tensor | None = None,
        *,
        fafa_query: Tensor | None = None,
    ) -> SimpleContextQuery:
        query = super().encode_query(
            query_scene,
            query_persons,
            query_boxes,
            selections,
            change,
            subject_pos,
            patch_hw,
            selection_mask,
            change_mask,
            query_person_mask,
            subject_mask,
            subject_token_mask,
            subject_ids,
            fafa_query=fafa_query,
        )
        length = change.shape[1]
        # StructuredComposition uses tokenizer spans and falls back to subject_pos.
        if subject_token_mask is None:
            subject_token_mask = F.one_hot(subject_pos, length)
        mentions = (
            subject_token_mask.bool()
            & query.subjects[..., None]
            & query.mask[:, None, 1 : 1 + length]
        )
        return SimpleContextQuery(**vars(query), mentions=mentions)

    def score_context(
        self,
        query: SimpleContextQuery,
        scene: Tensor,
        persons: Tensor,
        boxes: Tensor,
        patch_hw: tuple[int, int],
        person_mask: Tensor | None = None,
    ) -> tuple[Tensor, PersonMatching]:
        token = _subject_mentions.set(query.mentions)
        try:
            return super().score_context(
                query, scene, persons, boxes, patch_hw, person_mask
            )
        finally:
            _subject_mentions.reset(token)
