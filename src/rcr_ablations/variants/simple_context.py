"""Pool composed text and aligned person evidence separately for each Subject."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rcr.proposed.nn.model import RCRModel
from rcr.proposed.nn.reasoning import FineReasoner, ReasoningLayout


def _masked_mean(tokens: Tensor, valid: Tensor) -> Tensor:
    total = tokens.masked_fill(~valid[..., None], 0).sum(dim=-2)
    return total / valid.sum(dim=-1, keepdim=True).clamp_min(1)


class SimpleContextReasoner(nn.Module):
    """Score the composed CLS and the ordered Subject pools with one MLP."""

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

    def encode_condition(
        self,
        tokens: Tensor,
        text_mask: Tensor | None,
        mentions: Tensor,
        subjects: Tensor,
    ) -> Tensor:
        """Store one masked text mean per slot in QueryEncoding.condition."""
        valid = mentions.bool() & subjects[..., None]
        if text_mask is not None:
            valid = valid & text_mask[:, None].bool()
        return _masked_mean(tokens[:, None], valid)

    def forward(
        self,
        reference: Tensor,
        target: Tensor,
        selected: Tensor,
        subjects: Tensor,
        condition: Tensor,
        null_person: Tensor,
        query_mask: Tensor | None = None,
        query_key_bias: Tensor | None = None,
        *,
        aligned_boxes: Tensor,
        matched_mask: Tensor,
        layout: ReasoningLayout | None = None,
    ) -> Tensor:
        _, subject_count, people_count = selected.shape
        if subject_count > self.max_subjects:
            raise ValueError("query exceeds the model's Subject slot capacity")
        person_shape = (subject_count, people_count)
        offset = reference.shape[1] - subject_count * people_count
        selected = selected.bool() & subjects[..., None]
        if query_mask is not None:
            selected = selected & query_mask[:, offset:].bool().unflatten(
                1, person_shape
            )

        # The caller already substituted null_person for selected unmatched people.
        # Keep Full's dropout shape and residual normalization for each valid row.
        people = reference[:, offset:].masked_fill(~selected.flatten(1)[..., None], 0)
        target = target.masked_fill(~selected[..., None], 0).flatten(1, 2)
        injection = torch.cat((torch.zeros_like(reference[:, :offset]), target), dim=1)
        injected = self.norm_cross(people + self.dropout(injection)[:, offset:])
        pooled_people = _masked_mean(injected.unflatten(1, person_shape), selected)

        conditions = condition.masked_fill(~subjects[..., None], 0)
        slots = torch.cat((conditions, pooled_people), dim=-1)
        slots = F.pad(slots, (0, 0, 0, self.max_subjects - subject_count))
        features = torch.cat((reference[:, 0], slots.flatten(1)), dim=-1)
        score = self.score(features).squeeze(-1).float()
        # The packed scorer skips all-null candidates and leaves their H at zero.
        has_match = (matched_mask.bool() & selected).flatten(1).any(-1)
        return score.masked_fill(~has_match, 0)


class SimpleContext(RCRModel):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        role = self.composition.role
        # Preserve shared initialization and the subsequent training RNG.
        with torch.random.fork_rng(devices=[]):
            self.reasoner = SimpleContextReasoner(
                self.reasoner, role.embedding_dim, role.num_embeddings
            )
