"""Register an E1 readiness warmup with the exact historically cold input."""
import json
import sys
from pathlib import Path


root, token_file = map(Path, sys.argv[1:])
token_ids = json.loads(token_file.read_text())
if len(token_ids) != 450:
    raise ValueError("Expected the 450-token E1 prompt")
path = root / "sglang/srt/entrypoints/warmup.py"
source = path.read_text() + f'''

@warmup("moehy_prefill")
async def moehy_prefill(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    if disaggregation_mode != "null":
        raise ValueError("MoeHy warmup requires a combined Prefill/Decode server")
    request = GenerateReqInput(
        input_ids={token_ids!r},
        sampling_params={{"max_new_tokens": 1, "temperature": 0.0}},
        cache_salt="moehy-prefill-startup",
    )
    stream = tokenizer_manager.generate_request(request, None)
    async for result in stream:
        pass
    if result["meta_info"]["completion_tokens"] != 1:
        raise RuntimeError(f"MoeHy startup warmup failed: {{result['meta_info']}}")
'''
compile(source, str(path), "exec")
if path.is_symlink():
    path.unlink()
path.write_text(source)
