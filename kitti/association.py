from typing import List, Tuple
import numpy as np
import torch


class KittiAssociation:
    def match(
        self,
        cost_map: torch.Tensor,
        all_ids: List[int],
        label_seed: int,
        both_mask: np.ndarray = None,
        threshold_both: float = 1.5,
        threshold_only: float = 1.0,
        **kwargs,
    ) -> Tuple[List[int], int, List[int], List[int]]:

        n_det = cost_map.shape[0]
        if both_mask is None:
            both_mask = np.ones(n_det, dtype=bool)

        ids = [None] * n_det
        is_new = [False] * n_det
        assigned_pred_indices = set()

        for i in range(n_det):
            if not both_mask[i]:
                continue
            min_val, arg_min = torch.min(cost_map[i], dim=0)
            if min_val < threshold_both:
                min_pred_val, _ = torch.min(cost_map[:, arg_min], dim=0)
                if min_pred_val < min_val:
                    ids[i] = label_seed
                    label_seed += 1
                    is_new[i] = True
                else:
                    ids[i] = all_ids[arg_min]
                    assigned_pred_indices.add(arg_min.item())
                    cost_map[:, arg_min] = 100000
            else:
                ids[i] = label_seed
                label_seed += 1
                is_new[i] = True

        for i in range(n_det):
            if both_mask[i]:
                continue
            min_val, arg_min = torch.min(cost_map[i], dim=0)
            if min_val < threshold_only:
                min_pred_val, _ = torch.min(cost_map[:, arg_min], dim=0)
                if min_pred_val < min_val:
                    ids[i] = label_seed
                    label_seed += 1
                    is_new[i] = True
                else:
                    ids[i] = all_ids[arg_min]
                    assigned_pred_indices.add(arg_min.item())
                    cost_map[:, arg_min] = 100000
            else:
                ids[i] = label_seed
                label_seed += 1
                is_new[i] = True

        unmatched_det_idx = [i for i in range(n_det) if is_new[i]]
        unmatched_pred_ids = [
            all_ids[j] for j in range(len(all_ids)) if j not in assigned_pred_indices
        ]
        return ids, label_seed, unmatched_det_idx, unmatched_pred_ids
