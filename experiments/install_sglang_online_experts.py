"""Connect the grouped expert runner and shared-expert overlap to SGLang."""

import argparse
from pathlib import Path
import shutil


IMPORT = "from sglang import _hybrid_moe_online as hybrid_online\n"


def replace_once(source, old, new):
    if new in source:
        return source
    if source.count(old) != 1:
        raise ValueError(f"Expected a unique source anchor for {old!r}")
    return source.replace(old, new, 1)


def patch_overlap(source):
    if "hierarchical_combine" in source:
        return source
    source = replace_once(source, "import torch\n", "import torch\n" + IMPORT)
    source = replace_once(
        source,
        "        return self.experts(hidden_states, topk_output)\n",
        '        return hybrid_online.timed_mtp_phase("expert", self.experts, hidden_states, topk_output)\n',
    )
    flat_reduce = "            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)\n"
    combined = (
        "            final_hidden_states = hybrid_online.hierarchical_combine(\n"
        "                self, final_hidden_states, tensor_model_parallel_all_reduce\n"
        "            )\n"
    )
    measured = (
        "            final_hidden_states = hybrid_online.timed_mtp_phase(\n"
        '                "ep", hybrid_online.hierarchical_combine, self,\n'
        "                final_hidden_states, tensor_model_parallel_all_reduce,\n"
        "            )\n"
    )
    source = replace_once(source, combined if combined in source else flat_reduce, measured)
    gate = """        elif (
            self.alt_stream is not None
            and get_is_capture_mode()
            and not torch.compiler.is_compiling()
        ):
            final_hidden_states, shared_output = self.forward_normal_dual_stream(
                hidden_states, use_fused_gate=use_fused_gate
            )
"""
    return replace_once(source, gate, """        elif (
            self.alt_stream is not None
            and not torch.compiler.is_compiling()
            and (get_is_capture_mode() or hybrid_online.overlap_enabled(self, num_tokens))
        ):
            final_hidden_states, shared_output = self.forward_normal_dual_stream(
                hidden_states, use_fused_gate=use_fused_gate
            )
            if hybrid_online.overlap_enabled(self, num_tokens):
                hybrid_online.record(self, "shared_overlap", num_tokens)
""")


def patch_experts(source):
    source = replace_once(source, "import torch\n", "import torch\n" + IMPORT)
    previous = """                return hybrid_online.grouped_forward(
                    layer, dispatch_output, self.moe_runner_config, mode
                )
"""
    if previous in source:
        return replace_once(source, previous, """                from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

                output = hybrid_online.grouped_forward(
                    layer, dispatch_output, self.moe_runner_config, mode
                )
                return StandardCombineInput(hidden_states=output)
""")
    route = """            return self.forward_cuda(layer, dispatch_output)
        return self.forward_native(layer, dispatch_output)
"""
    return replace_once(source, route, """            mode = os.environ.get("HYBRID_MOE_ONLINE_EXPERTS", "native")
            if mode != "native":
                if mode not in ("grouped_bf16", "w4a16") or self.w13_swiglu_interleaved:
                    raise ValueError("Unsupported online expert mode or interleaved weights")
                from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

                output = hybrid_online.grouped_forward(
                    layer, dispatch_output, self.moe_runner_config, mode
                )
                return StandardCombineInput(hidden_states=output)
            return self.forward_cuda(layer, dispatch_output)
        return self.forward_native(layer, dispatch_output)
""")


def patch_mtp_trace(source):
    source = replace_once(source, "import torch\n", "import torch\n" + IMPORT)
    stages = (
        ("                batch_output.next_draft_input = (\n",
         "                return batch_output\n        else:\n",
         "draft_prefill", "                "),
        ("                    verify_input: EagleVerifyInput = self.draft_worker.draft(batch)\n",
         None, "draft", "                    "),
        ("            batch_output = self.verify(batch, grammar_barrier=grammar_barrier)\n",
         None, "verify", "            "),
        ("                    self.draft_worker._draft_extend_for_decode(batch, batch_output)\n",
         None, "draft_extend", "                    "),
    )
    for anchor, finish, name, indent in stages:
        before = f'{indent}hybrid_online.mtp_trace(self, "{name}", "begin")\n'
        after = f'{indent}hybrid_online.mtp_trace(self, "{name}", "end")\n'
        if finish:
            source = replace_once(source, anchor, before + anchor)
            source = replace_once(source, finish, after + finish)
        else:
            source = replace_once(source, anchor, before + anchor + after)
    init_anchor = "        self.adaptive_controller: Optional[AdaptiveController] = None\n"
    init_budget = (
        "        self.mtp_budget = (\n"
        "            hybrid_online.MtpBudget.from_config(server_args.speculative_adaptive_config)\n"
    )
    old_init = init_anchor + init_budget + "            if server_args.speculative_adaptive else None\n        )\n"
    source = replace_once(
        source, old_init if old_init in source else init_anchor,
        init_anchor + init_budget
        + "            if server_args.speculative_adaptive else hybrid_online.fixed_pair_budget()\n        )\n",
    )
    old_observe = (
        "        if self.mtp_budget is not None:\n"
        "            self.mtp_budget.observe(self.adaptive_controller, num_correct_drafts_per_req, batch_size)\n"
        "        elif self.adaptive_controller is not None:\n"
        "            self.adaptive_controller.on_verify_complete(\n"
    )
    source = replace_once(
        source,
        old_observe if old_observe in source else
        "        if self.adaptive_controller is not None:\n"
        "            self.adaptive_controller.on_verify_complete(\n",
        old_observe.replace("observe(self.adaptive_controller,", "observe(self,"),
    )
    source = replace_once(
        source,
        "    def verify(self, batch: ScheduleBatch, grammar_barrier=None):\n"
        "        return run_eagle_verify(\n",
        "    def verify(self, batch: ScheduleBatch, grammar_barrier=None):\n"
        "        verify = run_eagle_verify\n"
        "        if self.mtp_budget is not None:\n"
        "            from functools import partial\n\n"
        "            verify = partial(self.mtp_budget.verify, run_eagle_verify)\n"
        "        return verify(\n",
    )
    return replace_once(
        source,
        "    def activate_step_by_batch(self, batch_size: int) -> None:\n"
        "        if self.adaptive_controller is not None:\n"
        "            self.adaptive_controller.activate_step_by_batch(batch_size)\n",
        "    def activate_step_by_batch(self, batch_size: int) -> None:\n"
        "        if hybrid_online.cohort_pin_step(self):\n"
        "            return\n"
        "        if self.adaptive_controller is not None:\n"
        "            self.adaptive_controller.activate_step_by_batch(batch_size)\n",
    )


def patch_cohort_scheduler(source):
    source = replace_once(source, "import torch\n", "import torch\n" + IMPORT)
    source = replace_once(
        source,
        "            # Run decode (skip for prefill-only batches)\n"
        "            if not running_batch.is_empty() and not running_batch.is_prefill_only:\n"
        "                running_batch = self.update_running_batch(running_batch)\n"
        "                ret = running_batch if not running_batch.is_empty() else None\n"
        "            else:\n"
        "                ret = None\n",
        "            # Run decode (skip for prefill-only batches)\n"
        "            if not running_batch.is_empty() and not running_batch.is_prefill_only:\n"
        "                running_batch, ret = hybrid_online.cohort_dispatch(self, running_batch)\n"
        "            else:\n"
        "                ret = None\n",
    )
    return replace_once(
        source,
        "            # Launch the current batch\n"
        "            if batch:\n"
        "                result = self.run_batch(batch)\n"
        "                self.process_batch_result(batch, result)\n",
        "            # Launch the current batch\n"
        "            if batch:\n"
        "                result = self.run_batch(batch)\n"
        "                self.process_batch_result(batch, result)\n"
        "                hybrid_online.cohort_reattach(self, batch)\n",
    )


def patch_verify(source):
    source = replace_once(source, "import torch\n", "import torch\n" + IMPORT)
    stages = (
        ("    with plan_stream_ctx:\n        verify_forward_batch, can_run_cuda_graph = eagle_prepare_for_verify(\n",
         "    # Cover post-prepare rebinds:", "verify_plan"),
        ("    forward_batch_output = target_worker.forward_batch_generation(\n",
         "    logits_output = forward_batch_output.logits_output\n", "verify_target"),
        ("    # Sample\n", "    new_seq_lens = batch.seq_lens + accept_lens\n", "verify_sample"),
        ("    # Update mamba state for hybrid GDN models after verification\n",
         "    if not batch.forward_mode.is_idle():\n        accept_tokens = predict[accept_index]\n",
         "verify_commit"),
        ("        compute_spec_logprobs(batch, logits_output, predict, accept_index=accept_index)\n",
         None, "verify_logprobs"),
    )
    for start, end, name in stages:
        if name == "verify_target" and "forward_batch_output = hybrid_online.m4_numerics.trace_target_verify(" in source:
            continue
        indent = "        " if end is None else "    "
        before = f'{indent}hybrid_online.mtp_trace(target_worker, "{name}", "begin")\n'
        after = f'{indent}hybrid_online.mtp_trace(target_worker, "{name}", "end")\n'
        if end is None:
            source = replace_once(source, start, before + start + after)
        else:
            source = replace_once(source, start, before + start)
            source = replace_once(source, end, after + end)
    source = replace_once(
        source,
        "    forward_batch_output = target_worker.forward_batch_generation(\n"
        "        batch=None,\n        forward_batch=verify_forward_batch,\n        is_verify=True,\n    )\n",
        "    if hybrid_online.m4_numerics is not None:\n"
        "        forward_batch_output = hybrid_online.m4_numerics.trace_target_verify(\n"
        "            target_worker, batch, verify_input, verify_forward_batch\n        )\n"
        "    else:\n"
        "        forward_batch_output = target_worker.forward_batch_generation(\n"
        "            batch=None, forward_batch=verify_forward_batch, is_verify=True\n        )\n",
    )
    source = replace_once(
        source,
        "    maybe_detect_nan(logits_output.next_token_logits, \"verify: target model logits\")\n",
        "    if hybrid_online.m4_numerics is not None and not batch.forward_mode.is_idle():\n"
        "        m4_raw = hybrid_online.m4_numerics.verify_logits(batch, verify_input, logits_output.next_token_logits)\n"
        "    maybe_detect_nan(logits_output.next_token_logits, \"verify: target model logits\")\n",
    )
    return replace_once(
        source,
        "    if batch.return_logprob and not batch.forward_mode.is_idle():\n",
        "    if hybrid_online.m4_numerics is not None and not batch.forward_mode.is_idle():\n"
        "        hybrid_online.m4_numerics.verify(\n"
        "            target_worker, batch, verify_input, m4_raw,\n"
        "            predict, accept_lens, accept_index, new_seq_lens,\n"
        "        )\n"
        "    if batch.return_logprob and not batch.forward_mode.is_idle():\n",
    )


def patch_m4_fixed_worker(source):
    source = replace_once(source, "import torch\n", "import torch\n" + IMPORT)
    if "trace_target_extend" not in source:
        old = (
            "        if self.pp_group.is_last_rank:\n"
            "            out = self.model_runner.forward(\n"
            "                forward_batch,\n"
            "                pp_proxy_tensors=pp_proxy_tensors,\n"
            "            )\n"
        )
        new = (
            "        if self.pp_group.is_last_rank:\n"
            "            if hybrid_online.m4_numerics is not None and batch is not None and batch.forward_mode.is_extend():\n"
            "                out = hybrid_online.m4_numerics.trace_target_extend(\n"
            "                    self, batch, forward_batch,\n"
            "                    lambda: self.model_runner.forward(\n"
            "                        forward_batch,\n"
            "                        pp_proxy_tensors=pp_proxy_tensors,\n"
            "                    ),\n"
            "                )\n"
            "            else:\n"
            "                out = self.model_runner.forward(\n"
            "                    forward_batch,\n"
            "                    pp_proxy_tensors=pp_proxy_tensors,\n"
            "                )\n"
        )
        source = replace_once(source, old, new)
    if "trace_target_decode" not in source:
        tail = (
            "            else:\n"
            "                out = self.model_runner.forward(\n"
            "                    forward_batch,\n"
            "                    pp_proxy_tensors=pp_proxy_tensors,\n"
            "                )\n"
        )
        decode_branch = (
            "            elif hybrid_online.m4_numerics is not None and batch is not None:\n"
            "                out = hybrid_online.m4_numerics.trace_target_decode(\n"
            "                    self, batch, forward_batch,\n"
            "                    lambda: self.model_runner.forward(\n"
            "                        forward_batch,\n"
            "                        pp_proxy_tensors=pp_proxy_tensors,\n"
            "                    ),\n"
            "                )\n"
        )
        source = replace_once(source, tail, decode_branch + tail)
    anchor = "            # Delay sampling only for normal generation requests.\n"
    return replace_once(
        source, anchor,
        "            if hybrid_online.m4_numerics is not None and batch is not None and batch.forward_mode.is_decode():\n"
        "                hybrid_online.m4_numerics.decode(self, batch, forward_batch, logits_output.next_token_logits)\n"
        + anchor,
    )


def patch_flagos_eagle_kernels(source):
    source = replace_once(source, "import math\n", "import math\nimport os\n")
    source = replace_once(
        source,
        "_is_cuda = is_cuda()\n",
        '_is_cuda = is_cuda()\n'
        '_is_flagos_cuda = _is_cuda and os.environ.get("SGLANG_PLATFORM") == "sglang_fl"\n',
    )
    source = replace_once(
        source,
        "if _is_cuda or _is_hip or _is_musa:\n    from sgl_kernel import (\n",
        "if (_is_cuda and not _is_flagos_cuda) or _is_hip or _is_musa:\n"
        "    from sgl_kernel import (\n",
    )
    source = replace_once(
        source,
        "    elif _is_xpu:\n        sgl_build_tree_kernel_triton(\n",
        "    elif _is_xpu or _is_flagos_cuda:\n        sgl_build_tree_kernel_triton(\n",
    )
    source = replace_once(
        source,
        "    if _is_cuda or _is_hip or _is_musa:\n        from sgl_kernel import verify_tree_greedy\n",
        "    if (_is_cuda and not _is_flagos_cuda) or _is_hip or _is_musa:\n"
        "        from sgl_kernel import verify_tree_greedy\n",
    )
    return replace_once(
        source,
        "    elif _is_xpu:\n        verify_tree_greedy_triton(\n",
        "    elif _is_xpu or _is_flagos_cuda:\n        verify_tree_greedy_triton(\n",
    )


def patch_stream_token_ids(source):
    source = replace_once(
        source,
        """            if request.return_token_ids:
                raise ValueError(
                    "return_token_ids is not supported with streaming on "
                    "/v1/chat/completions. Please set stream=false when using "
                    "return_token_ids=true."
                )
""",
        """            if request.return_token_ids and not request.logprobs:
                raise ValueError("Streaming token IDs require logprobs=true.")
""",
    )
    source = replace_once(
        source,
        "                            content, n_prev_token, total_output_logprobs\n",
        "                            content, n_prev_token, total_output_logprobs, request.return_token_ids\n",
    )
    source = replace_once(
        source,
        "        total_output_logprobs: int,\n    ) -> ChoiceLogprobs:\n",
        "        total_output_logprobs: int,\n        return_token_ids: bool = False,\n"
        "    ) -> ChoiceLogprobs:\n",
    )
    return replace_once(
        source,
        "        token_logprobs = self._process_logprobs_tokens(logprobs, use_token_index=False)\n",
        "        token_logprobs = self._process_logprobs_tokens(logprobs, use_token_index=False)\n"
        "        if return_token_ids:\n"
        "            for token, (_, token_id, _) in zip(token_logprobs, output_token_logprobs, strict=True):\n"
        "                token.token_id = token_id\n",
    )


def patch_stream_token_schema(source):
    return replace_once(
        source,
        "class ChatCompletionTokenLogprob(BaseModel):\n    token: str\n",
        "class ChatCompletionTokenLogprob(BaseModel):\n    token: str\n"
        "    token_id: Optional[int] = Field(default=None, exclude_if=lambda value: value is None)\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlay", type=Path)
    parser.add_argument("--check", action="store_true",
                        help="Report each patch status without writing anything")
    args = parser.parse_args()
    root = args.overlay / "sglang/srt"
    edits = []
    mismatches = []
    for relative, patch in (
        ("models/qwen2_moe.py", patch_overlap),
        ("layers/quantization/unquant.py", patch_experts),
        ("speculative/eagle_worker_v2.py", patch_mtp_trace),
        ("speculative/eagle_worker_common.py", patch_verify),
        ("managers/scheduler.py", patch_cohort_scheduler),
        ("managers/tp_worker.py", patch_m4_fixed_worker),
        ("speculative/eagle_utils.py", patch_flagos_eagle_kernels),
        ("entrypoints/openai/serving_chat.py", patch_stream_token_ids),
        ("entrypoints/openai/protocol.py", patch_stream_token_schema),
    ):
        path = root / relative
        original = path.read_text(encoding="utf-8")
        try:
            updated = patch(original)
        except ValueError as error:
            mismatches.append(relative)
            print(f"MISMATCH {relative}: {error}")
            continue
        compile(updated, str(path), "exec")
        print(("APPLY " if updated != original else "UNCHANGED ") + relative)
        if updated != original:
            edits.append((path, updated))
    online = Path(__file__).with_name("qwen35_sglang_online.py")
    target = root.parent / "_hybrid_moe_online.py"
    current = target.read_bytes() if target.exists() else b""
    print(("APPLY " if current != online.read_bytes() else "UNCHANGED ") + str(target))

    launcher = args.overlay.parent / "launch-qwen35.sh"
    source = launcher.read_text(encoding="utf-8")
    start = "exec python -m sglang.launch_server"
    prefix, command, arguments = source.partition(start)
    if not command:
        raise ValueError("Missing SGLang launch command")
    # Replace the generated section as a unit so installing again cannot
    # append another set of MTP arguments.
    prefix = prefix.split("\nmtp=()\n", 1)[0].rstrip("\n") + "\n"
    _, model_arg, arguments = arguments.partition(" --model-path ")
    if not model_arg:
        raise ValueError("Missing Qwen35 model path")
    flags = """mtp=()
case "${HYBRID_MOE_ONLINE_MTP_STEPS:-0}" in
    0) ;;
    1|2|4)
        steps="$HYBRID_MOE_ONLINE_MTP_STEPS"
        mtp=(--speculative-algorithm NEXTN --speculative-eagle-topk 1
             --speculative-num-steps "$steps" --speculative-num-draft-tokens "$((steps + 1))")
        ;;
    *) echo "Expected an MTP step count of 0, 1, 2 or 4" >&2; exit 2 ;;
esac
if [[ "${HYBRID_MOE_MTP_SKIP_WARMUP:-0}" == 1 && ${#mtp[@]} -gt 0 ]]; then
    mtp+=(--skip-server-warmup)
fi
if [[ "${HYBRID_MOE_MTP_SYNC_SCHEDULER:-0}" == 1 ]]; then
    mtp+=(--disable-overlap-schedule)
fi
if [[ "${HYBRID_MOE_MTP_STAGE_TRACE:-0}" == 1 && ${#mtp[@]} -gt 0 ]]; then
    mtp+=(--decode-log-interval 1)
fi
mem_args=()
if [[ -n "${HYBRID_MOE_MTP_MEM_FRACTION:-}" ]]; then
    mem_args+=(--mem-fraction-static "$HYBRID_MOE_MTP_MEM_FRACTION")
fi
"""
    updated = prefix + flags + command + ' "${mtp[@]}" "${mem_args[@]}"' + model_arg + arguments
    if not updated.rstrip().endswith(' "$@"'):
        updated = updated.rstrip() + ' "$@"\n'
    print(("APPLY " if updated != source else "UNCHANGED ") + str(launcher))
    if mismatches:
        raise SystemExit(f"{len(mismatches)} patch anchors did not match")
    if args.check:
        return
    shutil.copyfile(online, target)
    for path, patched in edits:
        backup = path.with_suffix(".py.pre-hybrid-online")
        if not backup.exists():
            shutil.copy2(path, backup)
        staged = path.with_suffix(".py.hybrid-online-tmp")
        staged.write_text(patched, encoding="utf-8")
        staged.chmod(path.stat().st_mode & 0o777)
        staged.replace(path)
    if updated != source:
        backup = launcher.with_suffix(".sh.pre-hybrid-online")
        if not backup.exists():
            shutil.copy2(launcher, backup)
        staged = launcher.with_suffix(".sh.hybrid-online-tmp")
        staged.write_text(updated, encoding="utf-8")
        staged.chmod(launcher.stat().st_mode & 0o777)
        staged.replace(launcher)


if __name__ == "__main__":
    main()
