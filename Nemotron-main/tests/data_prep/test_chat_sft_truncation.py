# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json

import fsspec
import numpy as np
import pyarrow.parquet as pq
import pytest

from nemotron.data_prep.core import chat_sft_shard_core as core
from nemotron.data_prep.packing.spool import SequenceSpoolPaths, SequenceSpoolWriter


class CharacterTokenizer:
    eos_token_id = 0

    def encode(self, text, *, add_special_tokens):
        return [ord(character) for character in text]


@pytest.mark.parametrize(("pack_size", "max_doc_tokens"), [(64, 17), (32, None)])
def test_truncation_skips_only_subsequences_without_trainable_labels(tmp_path, monkeypatch, pack_size, max_doc_tokens):
    # Two subsequences from the same row. The second retains its first assistant label.
    chunks = [
        [{"role": "user", "content": "x" * 17}, {"role": "assistant", "content": "lost"}],
        [{"role": "user", "content": "y" * 16}, {"role": "assistant", "content": "kept"}],
    ]
    monkeypatch.setattr(
        core, "create_masked_messages", lambda messages, tokenizer, tools: [(part, messages) for part in chunks]
    )
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"messages": chunks[0]}) + "\n", encoding="utf-8")
    fs = fsspec.filesystem("file")
    output_dir = (tmp_path / "output").as_posix()
    spool_dir = f"{output_dir}/spool"
    packing_args = {
        "shard_index": 0,
        "output_dir": output_dir,
        "spool_dir": spool_dir,
        "output_fs": fs,
        "pack_size": pack_size,
        "algorithm": "first_fit_decreasing",
        "dtype": np.dtype("int32"),
        "seed": None,
    }

    stats = core.process_chat_sft_spool_core(
        **packing_args,
        files=[{"path": source.as_posix(), "local_path": None, "size": source.stat().st_size}],
        receipts_dir=f"{output_dir}/receipts",
        tokenizer=CharacterTokenizer(),
        messages_field="messages",
        tools_field="tools",
        chat_template=None,
        max_doc_tokens=max_doc_tokens,
        max_rows=None,
        used_in_filter=None,
        used_in_field="used_in",
    )
    assert stats["num_skipped_zero_loss_after_truncation"] == 1
    assert stats["num_output_sequences"] == 1
    assert stats["num_filtered"] == 0

    stats, _ = core.process_chat_sft_parquet_from_spool_core(**packing_args)
    assert stats["num_skipped_zero_loss_after_truncation"] == 1
    assert stats["num_sequences"] == 1
    assert pq.read_table(f"{output_dir}/shard_000000.parquet").to_pylist() == [
        {"input_ids": [ord("y")] * 16 + [ord("k")], "loss_mask": [0] * 15 + [1, 0], "seq_start_id": [0]}
    ]


@pytest.mark.parametrize("include_trainable", [True, False])
def test_packing_filters_truncated_spool_sequences_before_assigning_bins(tmp_path, include_trainable):
    fs = fsspec.filesystem("file")
    spool_dir = (tmp_path / "spool").as_posix()
    writer = SequenceSpoolWriter(fs=fs, paths=SequenceSpoolPaths.for_root(spool_dir))
    # The first token cannot be predicted and the last two are outside the pack limit.
    writer.append(list(range(10)), [1] + [0] * 7 + [1, 1])
    if include_trainable:
        writer.append([10, 11, 12, 13], [0, 0, 1, 0])
        writer.append(list(range(20, 30)), [0] * 7 + [1, 1, 1])
        writer.append([30, 31, 32, 33], [0, 1, 0, 0])
    writer.finalize()

    output_dir = (tmp_path / "output").as_posix()
    stats, _ = core.process_chat_sft_parquet_from_spool_core(
        shard_index=0,
        output_dir=output_dir,
        spool_dir=spool_dir,
        output_fs=fs,
        pack_size=8,
        algorithm="first_fit_decreasing",
        dtype=np.dtype("int32"),
        seed=None,
    )
    assert stats["num_skipped_zero_loss_after_truncation"] == 1
    assert stats["num_truncated_to_pack_size"] == (2 if include_trainable else 1)
    assert stats["num_sequences"] == (3 if include_trainable else 0)
    assert stats["num_packed_sequences"] == (2 if include_trainable else 0)
    assert stats["total_tokens"] == (16 if include_trainable else 0)

    rows = pq.read_table(f"{output_dir}/shard_000000.parquet").to_pylist()
    if include_trainable:
        assert rows == [
            {"input_ids": list(range(20, 28)), "loss_mask": [0] * 6 + [1, 0], "seq_start_id": [0]},
            {
                "input_ids": [10, 11, 12, 13, 30, 31, 32, 33],
                "loss_mask": [0, 1, 0, 0, 1, 0, 0, 0],
                "seq_start_id": [0, 4],
            },
        ]
    else:
        assert rows == []
