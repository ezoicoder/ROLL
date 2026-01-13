from typing import Any, Dict, List

import torch


def get_batch_size(data: Dict[str, Any]) -> int:
    """Get batch size from a padded tensor dict.

    Ported and minimally adapted from ``areal.utils.data.get_batch_size`` so that
    tau2 agentic workflows in ROLL can share the same batching semantics.
    """
    if not data:
        
        return 0

    am = data.get("attention_mask")
    if torch.is_tensor(am) and am.ndim >= 1:
        return int(am.shape[0])

    cu = data.get("cu_seqlens")
    if torch.is_tensor(cu) and cu.ndim >= 1 and cu.numel() >= 1:
        return max(int(cu.shape[0]) - 1, 0)

    mmi = data.get("multi_modal_input")
    if isinstance(mmi, list):
        return len(mmi)

    for v in data.values():
        if torch.is_tensor(v) and v.ndim >= 1:
            return int(v.shape[0])

    return 0


def concat_padded_tensors(
    tensor_dicts: List[Dict[str, Any]],
    pad_value: float = 0.0,
) -> Dict[str, Any]:
    """Concatenate and pad tensors from multiple dictionaries of padded tensors.

    This mirrors ``areal.utils.data.concat_padded_tensors`` and is used by the
    tau2 env manager to merge per-trajectory results into a single batch that
    follows the standard ROLL padded-tensor convention:
    - 2D tensors are treated as [batch, seq_len, ...] and padded along seq_len
    - ``attention_mask`` is padded with 0s
    - other feature tensors are padded with ``pad_value``
    - 1D tensors (e.g. rewards) are concatenated without extra padding
    - ``multi_modal_input`` lists are concatenated while preserving ordering
    """
    if not tensor_dicts:
        return {}

    # Ensure each dict has attention_mask so we can infer sequence lengths
    assert all("attention_mask" in td for td in tensor_dicts)

    # Find max sequence length across all dictionaries
    max_length = max(x["attention_mask"].shape[1] for x in tensor_dicts)
    result: Dict[str, Any] = {}

    # Handle optional multi-modal inputs
    has_any_multi_modal = any("multi_modal_input" in td for td in tensor_dicts)
    merged_multi_modal = None

    if has_any_multi_modal:
        merged_multi_modal = []

        # Merge multi-modal data maintaining per-dp correspondence
        for tensor_dict in tensor_dicts:
            td_batch_size = get_batch_size(tensor_dict)

            if "multi_modal_input" in tensor_dict:
                # Has multi_modal_input - extend the lists
                multi_modal = tensor_dict["multi_modal_input"]
            else:
                multi_modal = [{} for _ in range(td_batch_size)]

            merged_multi_modal.extend(multi_modal)

        result["multi_modal_input"] = merged_multi_modal

    # Process each key
    for key in tensor_dicts[0].keys():
        if key == "multi_modal_input":
            continue

        tensors_to_concat = []
        for tensor_dict in tensor_dicts:
            tensor = tensor_dict[key]

            # Skip 1D tensors like rewards: just concat directly
            if len(tensor.shape) == 1:
                tensors_to_concat.append(tensor)
                continue

            current_length = tensor.shape[1]
            if current_length < max_length:
                # Pad tensor to max_length
                pad_width = max_length - current_length
                if key == "attention_mask":
                    # Pad attention mask with 0s
                    padding = torch.zeros(
                        (tensor.shape[0], pad_width),
                        dtype=tensor.dtype,
                        device=tensor.device,
                    )
                else:
                    # Pad feature tensors with pad_value
                    padding = torch.full(
                        (tensor.shape[0], pad_width),
                        pad_value,
                        dtype=tensor.dtype,
                        device=tensor.device,
                    )

                tensor = torch.cat([tensor, padding], dim=1)

            tensors_to_concat.append(tensor)

        result[key] = torch.cat(tensors_to_concat, dim=0)

    return result


