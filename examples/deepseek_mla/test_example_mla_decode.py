import math

import pytest
import torch
import tilelang.testing
import example_mla_decode
import example_mla_decode_paged
import example_mla_decode_ws


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_example_mla_decode():
    example_mla_decode.main()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_mla_decode_ws():
    example_mla_decode_ws.main()


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    "cache_seqlen, num_kv_splits, block_size",
    [
        (1000, 4, 256),  # splits start inside a page (block_size > block_N)
        (100, 4, 64),  # 2 KV blocks for 4 splits: two splits are empty
    ],
)
def test_example_mla_decode_paged_split(cache_seqlen, num_kv_splits, block_size):
    torch.manual_seed(0)
    b, s_q, h_q, h_kv, d, dv = 4, 1, 128, 1, 576, 512
    cache_seqlens = torch.tensor([cache_seqlen + 2 * i for i in range(b)], dtype=torch.int32, device="cuda")
    max_seqlen_pad = math.ceil(cache_seqlens.max().item() / 256) * 256
    q = torch.randn(b, s_q, h_q, d, dtype=torch.float16, device="cuda")
    block_table = torch.arange(b * max_seqlen_pad // block_size, dtype=torch.int32, device="cuda").view(b, max_seqlen_pad // block_size)
    blocked_k = torch.randn(block_table.numel(), block_size, h_kv, d, dtype=torch.float16, device="cuda")
    # run_tilelang_mla checks the output against run_torch_mla.
    example_mla_decode_paged.run_tilelang_mla(
        q, block_table, blocked_k, max_seqlen_pad, block_size, b, s_q, cache_seqlens, h_q, h_kv, d, dv, True, torch.float16, num_kv_splits
    )


if __name__ == "__main__":
    tilelang.testing.main()
