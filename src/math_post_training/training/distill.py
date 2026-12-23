"""One resumable trainer for every token-level post-training method (notebooks 05, 06, 07, 07b, 09).

The methods differ only along two axes, so they share a single loop:

==================  ==================  =================================  ===========================
method              trajectories        teacher                            loss
==================  ==================  =================================  ===========================
``kd_offpolicy``    teacher answers     Qwen3-8B-AWQ (frozen)              reverse KL
``kd_onpolicy``     student samples     Qwen3-8B-AWQ (frozen)              reverse KL
``opsd``            student samples     student w/o adapter + ref solution clipped forward KL
``sft_continued``   teacher answers     none                               cross-entropy
==================  ==================  =================================  ===========================

Shared protocol: merged S1-Teacher + fresh LoRA (r=32, alpha=64, all linear layers), AdamW,
cosine schedule with 5% warm-up, 16 problems per optimizer step, one pass over the 3,321-problem
pool (208 steps), gradients accumulated one problem at a time and normalised by all completion
tokens in the batch. On-policy rollouts are sampled at T=1 for ``reuse`` optimizer steps at a
time. Checkpoints hold adapter, optimizer, scheduler, step and log, so a preempted run resumes
at the exact step with the same data order and rollout seeds.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from math_post_training.constants import ENDOFTEXT_ID, IM_END_ID, SEED, STOP_IDS, TEACHER, VOCAB_SIZE
from math_post_training.grading import check_answer
from math_post_training.training.common import FIXED_CONTINUATION, fixed_continuation_logp, lora_config, merge_adapter
from math_post_training.utils.io import atomic_write_json, read_jsonl
from math_post_training.utils.runtime import ProcessTimer, assert_same_config

log = logging.getLogger(__name__)

METHODS = {
    # method: (on_policy, objective, teacher kind)
    "kd_offpolicy": (False, "reverse_kl", "external"),
    "kd_onpolicy": (True, "reverse_kl", "external"),
    "opsd": (True, "clipped_forward_kl", "self"),
    "sft_continued": (False, "cross_entropy", None),
}


@dataclass
class DistillConfig:
    method: str = "kd_offpolicy"
    model_dir: str = "runs/s1_teacher/final"  # merged S1-Teacher checkpoint (local dir or Hub repo id)
    model_revision: str | None = None
    pool: str = "runs/pools/kd_pool.jsonl"
    output_dir: str = "runs/kd_offpolicy"
    teacher: str = TEACHER.repo
    teacher_revision: str | None = TEACHER.revision
    teacher_dtype: str = TEACHER.dtype
    lora_r: int = 32
    lora_alpha: int = 64
    lr: float = 5e-5
    batch: int = 16
    epochs: int = 1
    max_steps: int = -1  # -1: epochs x ceil(pool / batch)
    warmup_ratio: float = 0.05
    save_every: int = 20
    max_grad_norm: float = 1.0
    seed: int = SEED
    vocab: int = VOCAB_SIZE
    loss_chunk: int = 256
    # on-policy rollouts
    temperature: float = 1.0
    cap: int = 4096
    reuse: int = 2  # optimizer steps per rollout batch (rollout batch = reuse x batch)
    # OPSD
    clip: float | None = None  # per-entry clip tau of the forward KL; None = no clipping
    # memory probe before training: worst-case sequence, forward + backward, no update
    probe: bool = True
    probe_cap: int = 4096
    device: str = "cuda"
    stop_after: int = 0  # smoke test: save and exit at this step

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}; choose from {sorted(METHODS)}")

    @property
    def on_policy(self) -> bool:
        return METHODS[self.method][0]

    @property
    def objective(self) -> str:
        return METHODS[self.method][1]

    @property
    def teacher_kind(self) -> str | None:
        return METHODS[self.method][2]


def steps_per_epoch(pool_size: int, batch: int) -> int:
    return -(-pool_size // batch)


def epoch_order(seed: int, epoch: int, n: int) -> np.ndarray:
    """Fixed shuffled order of the pool for one pass."""
    return np.random.RandomState(seed + epoch).permutation(n)


def rollout_seed(seed: int, epoch: int, group: int) -> int:
    """Seed of one rollout batch: a resumed run regenerates exactly the same samples."""
    return seed * 100003 + epoch * 1000 + group


def cut_at_stop(generated: Sequence[int], stop_ids: Sequence[int] = STOP_IDS) -> list[int]:
    """Keep tokens up to and including the first stop token (all tokens if there is none)."""
    k = next((j for j, t in enumerate(generated) if t in stop_ids), None)
    return list(generated[: k + 1]) if k is not None else list(generated)


class DistillationTrainer:
    """Train (``train``) and merge (``merge``) one method; heavy objects can be injected for tests."""

    def __init__(self, cfg: DistillConfig, model: Any = None, tokenizer: Any = None, teacher: Any = None) -> None:
        self.cfg = cfg
        self.out = Path(cfg.output_dir)
        self.final = self.out / "final"
        self.out.mkdir(parents=True, exist_ok=True)
        self.pool = read_jsonl(cfg.pool)
        self.tok = tokenizer
        self._model = model
        self._teacher = teacher
        self.timer = ProcessTimer(self.out / "processes.json")
        assert_same_config(
            self.out / "config.json", {k: v for k, v in asdict(cfg).items() if k not in ("stop_after", "device")}
        )

    # ------------------------------------------------------------------ helpers
    def encode(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False).input_ids)

    def _load_tokenizer(self) -> None:
        if self.tok is None:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(self.cfg.model_dir, revision=self.cfg.model_revision)
        if len(self.tok) != self.cfg.vocab:
            raise ValueError(f"tokenizer has {len(self.tok)} entries, config expects {self.cfg.vocab}")

    def completion_logits(self, model: Any, p_ids: list[int], c_ids: list[int]) -> Any:
        """Logits at the positions predicting the completion tokens: ``[len(c_ids), vocab]``."""
        import torch

        x = torch.tensor([p_ids + c_ids], device=self.device)
        return model(input_ids=x, use_cache=False).logits[
            0, len(p_ids) - 1 : len(p_ids) - 1 + len(c_ids), : self.cfg.vocab
        ]

    def fixed_logp(self, model: Any, adapter_off: bool = False) -> Any:
        """Log-probs of a fixed continuation of the first prompt: tracks drift of the self-teacher."""
        prompt = self.encode(self.pool[0]["prompt"])
        return fixed_continuation_logp(model, prompt, self.encode(FIXED_CONTINUATION), self.cfg.vocab, adapter_off)

    @property
    def device(self) -> str:
        return self.cfg.device

    # ------------------------------------------------------------------ setup
    def _setup_student(self) -> None:
        import torch
        from peft import get_peft_model

        base = self._model
        if base is None:
            from transformers import AutoModelForCausalLM

            base = AutoModelForCausalLM.from_pretrained(
                self.cfg.model_dir, revision=self.cfg.model_revision, dtype=torch.bfloat16
            ).to(self.device)
        base.config.use_cache = False
        self.model = get_peft_model(base, lora_config(self.cfg.lora_r, self.cfg.lora_alpha))
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()
        self.model.train()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.init = [p.detach().float().cpu().clone() for p in self.params]
        self.init_hash = hashlib.sha256(b"".join(v.numpy().tobytes() for v in self.init)).hexdigest()[:12]

    def _setup_teacher(self) -> None:
        import torch

        from math_post_training.losses import eos_swap_index

        if self.cfg.teacher_kind != "external":
            self.teacher = None
            return
        teacher = self._teacher
        if teacher is None:
            from transformers import AutoModelForCausalLM

            kwargs = {"device_map": {"": 0}} if self.device == "cuda" else {}
            teacher = AutoModelForCausalLM.from_pretrained(
                self.cfg.teacher,
                revision=self.cfg.teacher_revision,
                dtype=getattr(torch, self.cfg.teacher_dtype),
                **kwargs,
            )
            if self.device != "cuda":
                teacher = teacher.to(self.device)
        self.teacher = teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.col = eos_swap_index(self.cfg.vocab, self.device)

    # ------------------------------------------------------------------ teacher and loss
    def teacher_logits(self, row: dict[str, Any], c_ids: list[int]) -> Any:
        import torch

        if self.cfg.teacher_kind == "external":
            with torch.no_grad():
                return self.completion_logits(self.teacher, self.prompt_ids[row["problem_id"]], c_ids)[:, self.col]
        if self.cfg.teacher_kind == "self":  # same network, adapter off, prompt with the reference solution
            self.model.eval()
            with torch.no_grad(), self.model.disable_adapter():
                out = self.completion_logits(self.model, self.tprompt_ids[row["problem_id"]], c_ids)
            self.model.train()
            return out
        return None

    def loss(self, row: dict[str, Any], c_ids: list[int]) -> tuple[Any, float, float]:
        """Summed loss over the completion tokens, plus (unclipped KL, clipped entries) for OPSD."""
        from math_post_training import losses

        t = self.teacher_logits(row, c_ids)
        s = self.completion_logits(self.model, self.prompt_ids[row["problem_id"]], c_ids)
        chunk = self.cfg.loss_chunk
        if self.cfg.objective == "reverse_kl":
            return losses.reverse_kl_sum(s, t, chunk), 0.0, 0.0
        if self.cfg.objective == "clipped_forward_kl":
            loss, raw, n_clip = losses.clipped_forward_kl_sum(s, t, self.cfg.clip, chunk)
            return loss, raw.item(), n_clip.item()
        return losses.cross_entropy_sum(s, c_ids, chunk), 0.0, 0.0

    # ------------------------------------------------------------------ rollouts
    def rollout(self, idx: list[int], seed: int) -> tuple[list[list[int]], dict[str, float]]:
        """Sample one answer per problem from the current student (T=1, no top-k/top-p)."""
        import torch

        prompts = [self.prompt_ids[self.pool[i]["problem_id"]] for i in idx]
        width = max(map(len, prompts))
        x = torch.tensor([[ENDOFTEXT_ID] * (width - len(p)) + p for p in prompts], device=self.device)  # left padding
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        torch.manual_seed(seed)
        self.model.eval()
        t0 = time.time()
        padded_vocab = self.model.config.vocab_size
        with torch.no_grad():
            out = self.model.generate(
                input_ids=x,
                attention_mask=mask,
                do_sample=True,
                temperature=self.cfg.temperature,
                top_k=0,
                top_p=1.0,
                max_new_tokens=self.cfg.cap,
                use_cache=True,
                eos_token_id=[IM_END_ID, ENDOFTEXT_ID],
                pad_token_id=ENDOFTEXT_ID,
                suppress_tokens=list(range(self.cfg.vocab, padded_vocab)) or None,
            )
        if self.device == "cuda":
            torch.cuda.synchronize()
        secs = time.time() - t0
        self.model.train()
        comps = [cut_at_stop(g) for g in out[:, width:].tolist()]
        cut = [not c or c[-1] not in STOP_IDS for c in comps]
        correct = [
            not u and check_answer(self.pool[i]["gold"], self.tok.decode(c[:-1], skip_special_tokens=False))[0]
            for i, c, u in zip(idx, comps, cut, strict=True)
        ]
        return comps, {
            "roll_batch": len(idx),
            "roll_seconds": round(secs, 1),
            "roll_len_mean": float(np.mean([len(c) for c in comps])),
            "roll_cut_share": float(np.mean(cut)),
            "roll_accuracy": float(np.mean(correct)),
        }

    # ------------------------------------------------------------------ train
    def _probe(self, opt: Any) -> tuple[int, float]:
        """Forward + backward on the worst-case sequence, so an out-of-memory error happens before step 1."""
        import torch

        key = "tprompt" if self.cfg.teacher_kind == "self" else "prompt"
        lens = [len(self.encode(r[key])) for r in self.pool]
        if self.cfg.on_policy:
            i = int(np.argmax(lens))
            filler = self.pool[i].get("answer_ids") or self.encode("x + 1 = 2, so x = 1. ")
            c = (filler * self.cfg.probe_cap)[: self.cfg.probe_cap]
        else:
            i = int(np.argmax([n + len(r["answer_ids"]) for n, r in zip(lens, self.pool, strict=True)]))
            c = self.pool[i]["answer_ids"]
        loss = self.loss(self.pool[i], c)[0] / len(c)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss in the memory probe")
        loss.backward()
        opt.zero_grad(set_to_none=True)
        peak = torch.cuda.max_memory_allocated() / 2**30 if self.device == "cuda" else 0.0
        return len(c) + lens[i], peak

    def train(self) -> dict[str, Any]:
        import torch
        from transformers import get_cosine_schedule_with_warmup, set_seed

        cfg = self.cfg
        with self.timer.track("train"):
            set_seed(cfg.seed)
            self._load_tokenizer()
            self.prompt_ids = {r["problem_id"]: self.encode(r["prompt"]) for r in self.pool}
            self.tprompt_ids = {r["problem_id"]: self.encode(r["tprompt"]) for r in self.pool if "tprompt" in r}
            self._setup_student()
            self._setup_teacher()

            opt = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=0.0)
            per_epoch = steps_per_epoch(len(self.pool), cfg.batch)
            total = cfg.epochs * per_epoch if cfg.max_steps < 0 else cfg.max_steps
            sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
            if cfg.on_policy and (per_epoch % cfg.reuse or cfg.save_every % cfg.reuse):
                raise ValueError("rollout groups (reuse) must divide both the epoch length and save_every")

            ckpt = self.out / "ckpt.pt"
            history: list[dict[str, Any]] = []
            step = 0
            if ckpt.exists():
                state = torch.load(ckpt, map_location="cpu")
                for p, v in zip(self.params, state["adapter"], strict=True):
                    p.data.copy_(v.to(p.device))
                opt.load_state_dict(state["opt"])
                sched.load_state_dict(state["sched"])
                history, step = state["log"], state["step"]
                log.info("resuming from step %d", step)

            def save() -> None:
                tmp = ckpt.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "adapter": [p.detach().cpu() for p in self.params],
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "step": step,
                        "log": history,
                    },
                    tmp,
                )
                os.replace(tmp, ckpt)

            teacher_ref = self.fixed_logp(self.model, adapter_off=True) if cfg.teacher_kind == "self" else None
            probe = self._probe(opt) if cfg.probe and step == 0 else (0, 0.0)
            log.info(
                "%d problems | %d steps/pass | %d steps | init adapter %s | probe %s",
                len(self.pool),
                per_epoch,
                total,
                self.init_hash,
                probe,
            )

            cache: dict[str, Any] = {"group": None}
            while step < total:
                t0 = time.time()
                epoch, within = divmod(step, per_epoch)
                order = epoch_order(cfg.seed, epoch, len(self.pool))
                idx = order[within * cfg.batch : (within + 1) * cfg.batch].tolist()
                stats: dict[str, float] = {}
                if cfg.on_policy:
                    group = within // cfg.reuse
                    if cache["group"] != (epoch, group):
                        g_idx = order[group * cfg.reuse * cfg.batch : (group + 1) * cfg.reuse * cfg.batch].tolist()
                        comps, stats = self.rollout(g_idx, rollout_seed(cfg.seed, epoch, group))
                        cache = {"group": (epoch, group), "comps": dict(zip(g_idx, comps, strict=True))}
                    answers = [cache["comps"][i] for i in idx]
                else:
                    answers = [self.pool[i]["answer_ids"] for i in idx]

                n_tok = sum(len(c) for c in answers)
                loss_sum = raw_sum = clipped = 0.0
                for i, c in zip(idx, answers, strict=True):
                    loss, raw, n_clip = self.loss(self.pool[i], c)
                    loss = loss / n_tok  # token mean over the whole optimizer batch
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at step {step + 1}")
                    loss.backward()
                    loss_sum += loss.item()
                    raw_sum += raw / n_tok
                    clipped += n_clip
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm))
                if not np.isfinite(grad_norm):
                    raise FloatingPointError(f"non-finite gradient norm at step {step + 1}")
                lr = sched.get_last_lr()[0]
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                row = {
                    "step": step,
                    "epoch": epoch,
                    "loss": loss_sum,
                    "grad_norm": grad_norm,
                    "lr": lr,
                    "tokens": n_tok,
                    "len_mean": n_tok / len(idx),
                    "cut_share": float(np.mean([c[-1] not in STOP_IDS for c in answers])),
                    "seconds": round(time.time() - t0, 1),
                    **stats,
                }
                if cfg.objective == "clipped_forward_kl":
                    row |= {"kl_raw": raw_sum, "clipped_per_token": clipped / n_tok}
                history.append(row)
                log.info("%s", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
                stop_now = bool(cfg.stop_after) and step >= cfg.stop_after
                if step % cfg.save_every == 0 or step == total or stop_now:
                    save()
                if stop_now:
                    break

            delta = float(
                torch.sqrt(
                    sum(
                        ((p.detach().float().cpu() - v) ** 2).sum() for p, v in zip(self.params, self.init, strict=True)
                    )
                )
            )
            checks = {
                "global_step": step,
                "init_hash": self.init_hash,
                "adapter_delta_l2": delta,
                "probe_tokens": probe[0],
                "probe_peak_gb": probe[1],
            }
            if teacher_ref is not None:  # the self-teacher must stay frozen while the adapter trains
                checks["teacher_drift"] = float(
                    (self.fixed_logp(self.model, adapter_off=True) - teacher_ref).abs().max()
                )
            atomic_write_json(self.out / f"checks_{'stop' if cfg.stop_after else 'end'}.json", checks)
            atomic_write_json(self.out / "log_history.json", history)
            if step >= total:
                self.model.save_pretrained(self.final / "adapter")
        summary = {
            "config": asdict(cfg),
            "steps": step,
            **checks,
            "gpu_hours_train": round(self.timer.hours("train"), 3),
            "log_history": history,
        }
        if step >= total:
            atomic_write_json(self.final / "train_summary.json", summary)
        return summary

    # ------------------------------------------------------------------ merge
    def merge(self) -> dict[str, float]:
        """Merge the adapter into the base weights and check the fixed-continuation log-probs agree."""
        with self.timer.track("merge"):
            self._load_tokenizer()
            result = merge_adapter(
                self.cfg.model_dir,
                self.final / "adapter",
                self.final,
                self.encode(self.pool[0]["prompt"]),
                self.tok,
                self.device,
                base_model=self._model,
            )
        return {**result, "gpu_hours_merge": round(self.timer.hours("merge"), 3)}
