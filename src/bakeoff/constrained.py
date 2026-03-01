"""Token-level JSON Schema finite-state LogitsProcessor for ExtractionOutput."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from transformers import LogitsProcessor

from bakeoff.schema import ACTOR_CLASSES

_FIXED_KEYS = {
    "k_reg": '{"regulator"',
    "k_circ": ',"circular_number":"',
    "k_issue": ',"issue_date":"',
    "k_eff": ',"effective_date"',
    "k_ents": ',"entity_types":["',
    "k_amend": ',"amended_or_replaced"',
    "k_obs": ',"obligations":[{"type":"',
    "k_actor_txt": ',"actor_text"',
    "k_actor_cls": ',"actor_class":"',
    "k_action": ',"action":"',
    "k_cond": ',"condition"',
    "k_dl_open": ',"deadline":{"text"',
    "k_dl_kind": ',"kind":"',
    "k_dl_none_rest": ',"on":null,"amount":null,"unit":null,"anchor":null,"every":null}',
    "k_dl_date_on": ',"on":"',
    "k_dl_date_rest": ',"amount":null,"unit":null,"anchor":null,"every":null}',
    "k_dl_rel_amt": ',"on":null,"amount":',
    "k_dl_rel_unit": ',"unit":"',
    "k_dl_rel_anchor": ',"anchor"',
    "k_dl_rel_end": ',"every":null}',
    "k_dl_per_rest": ',"on":null,"amount":null,"unit":null,"anchor":null,"every":"',
    "k_dl_ref_rest": ',"on":null,"amount":null,"unit":null,"every":null,"anchor"',
    "k_xref": ',"cross_refs"',
    "k_ev": ',"evidence":"',
}

_REGULATORS = (':"RBI"', ':"SEBI"')
_OB_TYPES = ('obligation"', 'prohibition"')
_DL_KINDS = ('none"', 'date"', 'relative"', 'periodic"', 'reference"')
_DL_UNITS = ('hour"', 'day"', 'working_day"', 'week"', 'month"', 'year"')
_DL_EVERYS = ('daily"', 'weekly"', 'monthly"', 'quarterly"', 'half_yearly"', 'annually"')
_QUOTED_ACTORS = tuple(f'{a}"' for a in ACTOR_CLASSES)
_DATE_PIECE_RE = re.compile(r"^[0-9-]+$")


def _is_valid_date_prefix(cand: str) -> bool:
    """Return True if cand (len <= 10) is a valid prefix of YYYY-MM-DD."""
    if len(cand) > 10:
        return False
    for idx, ch in enumerate(cand):
        if idx == 0 and ch != "2":
            return False
        if idx == 1 and ch != "0":
            return False
        if idx in (2, 3) and not ch.isdigit():
            return False
        if idx in (4, 7) and ch != "-":
            return False
        if idx == 5 and ch not in "01":
            return False
        if idx == 6:
            valid = "123456789" if cand[5] == "0" else "012"
            if ch not in valid:
                return False
        if idx == 8:
            valid = "012" if cand[5:7] == "02" else "0123"
            if ch not in valid:
                return False
        if idx == 9:
            month = cand[5:7]
            day_tens = cand[8]
            if day_tens == "0" and ch == "0":
                return False
            if day_tens == "3":
                valid = "0" if month in ("04", "06", "09", "11") else "01"
                if ch not in valid:
                    return False
            elif not ch.isdigit():
                return False
    return True


class _VocabIndex:
    """Precomputed token-piece index for one tokenizer."""

    def __init__(self, tokenizer: Any) -> None:
        vocab_size = len(tokenizer)
        special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
        pieces: list[str] = [""] * vocab_size
        str_safe_ids: list[int] = []
        quote_ids: list[int] = []
        digit_pieces: dict[int, str] = {}
        date_part_pieces: list[tuple[int, str]] = []
        hyphen_ids: list[int] = []
        comma_ids: list[int] = []
        rbracket_ids: list[int] = []
        non_empty_ascii: dict[int, str] = {}

        for tid in range(vocab_size):
            if tid in special_ids:
                continue
            piece = tokenizer.decode(
                [tid], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            if not piece or "\ufffd" in piece:
                continue
            pieces[tid] = piece

            if piece == '"':
                quote_ids.append(tid)
            if piece == "-":
                hyphen_ids.append(tid)
            if piece == ",":
                comma_ids.append(tid)
            if piece == "]":
                rbracket_ids.append(tid)
            if piece.isdigit() and piece.isascii():
                digit_pieces[tid] = piece
            if piece.isascii() and len(piece) <= 4 and _DATE_PIECE_RE.fullmatch(piece):
                date_part_pieces.append((tid, piece))
            if piece.isascii() and len(piece) <= 24:
                non_empty_ascii[tid] = piece

            if (
                '"' not in piece
                and "\\" not in piece
                and "\n" not in piece
                and "\r" not in piece
                and "\t" not in piece
                and "<think" not in piece
                and len(piece) <= 24
            ):
                try:
                    json.loads(f'"{piece}"')
                    str_safe_ids.append(tid)
                except json.JSONDecodeError:
                    pass

        self.vocab_size = vocab_size
        self.pieces = pieces
        self.str_safe_tensor = torch.tensor(str_safe_ids, dtype=torch.long)
        self.quote_tensor = torch.tensor(quote_ids, dtype=torch.long)
        self.str_safe_plus_quote_tensor = torch.cat([self.str_safe_tensor, self.quote_tensor])
        self.digit_pieces = digit_pieces
        self.date_part_pieces = date_part_pieces
        self.single_digit_tensor = torch.tensor(
            [tid for tid, p in digit_pieces.items() if len(p) == 1], dtype=torch.long
        )
        self.hyphen_tensor = torch.tensor(hyphen_ids, dtype=torch.long)
        self.comma_tensor = torch.tensor(comma_ids, dtype=torch.long)
        self.rbracket_tensor = torch.tensor(rbracket_ids, dtype=torch.long)
        self.non_empty_ascii = non_empty_ascii
        self._exact_cache: dict[str, torch.Tensor] = {}
        self._enum_cache: dict[tuple[tuple[str, ...], str], torch.Tensor] = {}
        self._date_cache: dict[str, torch.Tensor] = {}

    def allowed_for_target_suffix(self, rem: str) -> torch.Tensor:
        if rem in self._exact_cache:
            return self._exact_cache[rem]
        best_tid: int | None = None
        best_len = 0
        for tid, piece in self.non_empty_ascii.items():
            if len(piece) > best_len and rem.startswith(piece):
                best_len = len(piece)
                best_tid = tid
        if best_tid is None:
            for tid, piece in enumerate(self.pieces):
                if piece and len(piece) > best_len and rem.startswith(piece):
                    best_len = len(piece)
                    best_tid = tid
        t = (
            torch.tensor([best_tid], dtype=torch.long)
            if best_tid is not None
            else torch.empty(0, dtype=torch.long)
        )
        self._exact_cache[rem] = t
        return t

    def allowed_for_enum(self, options: tuple[str, ...], buf: str) -> torch.Tensor:
        key = (options, buf)
        if key in self._enum_cache:
            return self._enum_cache[key]
        matching = [opt for opt in options if opt.startswith(buf)]
        ids: list[int] = []
        for tid, piece in self.non_empty_ascii.items():
            cand = buf + piece
            if any(opt.startswith(cand) for opt in matching):
                ids.append(tid)
        t = torch.tensor(ids, dtype=torch.long)
        self._enum_cache[key] = t
        return t

    def allowed_for_date_prefix(self, buf: str) -> torch.Tensor:
        if len(buf) >= 10:
            return self.quote_tensor
        if buf in self._date_cache:
            return self._date_cache[buf]
        ids = [tid for tid, piece in self.date_part_pieces if _is_valid_date_prefix(buf + piece)]
        t = torch.tensor(ids, dtype=torch.long) if ids else self.single_digit_tensor
        self._date_cache[buf] = t
        return t


_INDEX_CACHE: dict[int, _VocabIndex] = {}


def get_vocab_index(tokenizer: Any) -> _VocabIndex:
    key = id(tokenizer)
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = _VocabIndex(tokenizer)
    return _INDEX_CACHE[key]


@dataclass
class _SeqState:
    """Per-sequence JSON Schema finite-state cursor."""

    stage: str = "fixed"
    buf: str = ""
    target: str = _FIXED_KEYS["k_reg"]
    next_stage: str = "enum_reg"
    enum_opts: tuple[str, ...] = ()
    str_min: int = 1
    str_max: int = 120
    list_count: int = 0
    dl_kind: str = "none"
    done: bool = False
    trace: list[str] = field(default_factory=list)


class ExtractionSchemaLogitsProcessor(LogitsProcessor):
    """Enforce exact ExtractionOutput JSON Schema syntax, enums, and dates via logit masking."""

    def __init__(
        self, tokenizer: Any, prompt_width: int, max_new_tokens: int, eos_token_id: int
    ) -> None:
        self.tokenizer = tokenizer
        self.idx = get_vocab_index(tokenizer)
        self.prompt_width = prompt_width
        self.max_new_tokens = max_new_tokens
        self.eos_token_id = eos_token_id
        self._states: list[_SeqState] = []
        self._dev_tensors: dict[tuple[tuple[int, ...], str], torch.Tensor] = {}
        self._eos_dev: torch.Tensor | None = None
        self._dense_masks: dict[tuple[str, str, torch.dtype], torch.Tensor] = {}

    def _dense_mask(
        self, allowed: torch.Tensor, device: torch.device, dtype: torch.dtype, vocab_n: int
    ) -> torch.Tensor:
        if allowed is self.idx.str_safe_tensor:
            tag = "str_safe"
        elif allowed is self.idx.str_safe_plus_quote_tensor:
            tag = "str_safe_q"
        else:
            mask = torch.full((vocab_n,), -1e9, dtype=dtype, device=device)
            idx_dev = allowed.to(device)
            mask[idx_dev[idx_dev < vocab_n]] = 0.0
            return mask
        key = (tag, str(device), dtype)
        cached = self._dense_masks.get(key)
        if cached is not None and cached.shape[0] == vocab_n:
            return cached
        mask = torch.full((vocab_n,), -1e9, dtype=dtype, device=device)
        idx_dev = allowed.to(device)
        mask[idx_dev[idx_dev < vocab_n]] = 0.0
        self._dense_masks[key] = mask
        return mask

    def _to_dev(self, t: torch.Tensor, device: torch.device) -> torch.Tensor:
        if t.device == device:
            return t
        if t.numel() <= 16:
            key = (tuple(t.tolist()), str(device))
            cached = self._dev_tensors.get(key)
            if cached is not None:
                return cached
            moved = t.to(device)
            if len(self._dev_tensors) < 512:
                self._dev_tensors[key] = moved
            return moved
        attr_name = f"_cached_{id(t)}_{device.type}_{device.index}"
        cached = getattr(self, attr_name, None)
        if isinstance(cached, torch.Tensor) and cached.device == device:
            return cached
        moved = t.to(device)
        setattr(self, attr_name, moved)
        return moved

    def _advance_state(self, st: _SeqState, piece: str) -> None:
        st.buf += piece
        while True:
            if st.stage == "done":
                st.done = True
                return

            if st.stage == "fixed":
                if st.buf != st.target:
                    return
                st.buf = ""
                st.stage = st.next_stage
                if st.stage == "done":
                    st.done = True
                    return
                if st.stage == "enum_reg":
                    st.enum_opts = _REGULATORS
                elif st.stage == "enum_actor_list":
                    st.enum_opts = _QUOTED_ACTORS
                elif st.stage == "enum_ob_type":
                    st.enum_opts = _OB_TYPES
                elif st.stage == "enum_actor_cls":
                    st.enum_opts = _QUOTED_ACTORS
                elif st.stage == "enum_dl_kind":
                    st.enum_opts = _DL_KINDS
                elif st.stage == "enum_dl_unit":
                    st.enum_opts = _DL_UNITS
                elif st.stage == "enum_dl_every":
                    st.enum_opts = _DL_EVERYS
                continue

            if st.stage.startswith("enum_"):
                if st.buf not in st.enum_opts:
                    return
                chosen = st.buf
                st.buf = ""
                if st.stage == "enum_reg":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_circ"]
                    st.next_stage = "str_circ"
                    st.str_min, st.str_max = 4, 64
                elif st.stage == "enum_actor_list":
                    st.list_count += 1
                    st.stage = "after_actor_item"
                elif st.stage == "enum_ob_type":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_actor_txt"]
                    st.next_stage = "opt_actor_txt"
                elif st.stage == "enum_actor_cls":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_action"]
                    st.next_stage = "str_action"
                    st.str_min, st.str_max = 6, 300
                elif st.stage == "enum_dl_kind":
                    st.dl_kind = chosen.rstrip('"')
                    if st.dl_kind == "none":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_dl_none_rest"]
                        st.next_stage = "fixed_xref"
                    elif st.dl_kind == "date":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_dl_date_on"]
                        st.next_stage = "date_dl_on"
                    elif st.dl_kind == "relative":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_dl_rel_amt"]
                        st.next_stage = "int_dl_amt"
                    elif st.dl_kind == "periodic":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_dl_per_rest"]
                        st.next_stage = "enum_dl_every"
                    else:
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_dl_ref_rest"]
                        st.next_stage = "opt_dl_anchor"
                elif st.stage == "enum_dl_unit":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_dl_rel_anchor"]
                    st.next_stage = "opt_dl_anchor"
                elif st.stage == "enum_dl_every":
                    st.stage = "fixed"
                    st.target = "}"
                    st.next_stage = "fixed_xref"
                continue

            if st.stage in (
                "str_circ",
                "str_actor_txt",
                "str_action",
                "str_cond",
                "str_dl_txt",
                "str_dl_anchor",
                "str_amend_item",
                "str_xref_item",
                "str_ev",
            ):
                if not st.buf.endswith('"'):
                    return
                st.buf = ""
                if st.stage == "str_circ":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_issue"]
                    st.next_stage = "date_issue"
                elif st.stage == "str_actor_txt":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_actor_cls"]
                    st.next_stage = "enum_actor_cls"
                elif st.stage == "str_action":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_cond"]
                    st.next_stage = "opt_cond"
                elif st.stage == "str_cond":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_dl_open"]
                    st.next_stage = "opt_dl_txt"
                elif st.stage == "str_dl_txt":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_dl_kind"]
                    st.next_stage = "enum_dl_kind"
                elif st.stage == "str_dl_anchor":
                    if st.dl_kind == "relative":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_dl_rel_end"]
                        st.next_stage = "fixed_xref"
                    else:
                        st.stage = "fixed"
                        st.target = "}"
                        st.next_stage = "fixed_xref"
                elif st.stage == "str_amend_item":
                    st.list_count += 1
                    st.stage = "after_amend_item"
                elif st.stage == "str_xref_item":
                    st.list_count += 1
                    st.stage = "after_xref_item"
                elif st.stage == "str_ev":
                    st.stage = "fixed"
                    st.target = "}]}"
                    st.next_stage = "done"
                continue

            if st.stage in ("date_issue", "date_eff", "date_dl_on"):
                if len(st.buf) < 11:
                    return
                st.buf = ""
                if st.stage == "date_issue":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_eff"]
                    st.next_stage = "opt_eff"
                elif st.stage == "date_eff":
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_ents"]
                    st.next_stage = "enum_actor_list"
                    st.list_count = 0
                else:
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_dl_date_rest"]
                    st.next_stage = "fixed_xref"
                continue

            if st.stage in ("opt_eff", "opt_actor_txt", "opt_cond", "opt_dl_txt", "opt_dl_anchor"):
                if st.buf == ":null":
                    st.buf = ""
                    if st.stage == "opt_eff":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_ents"]
                        st.next_stage = "enum_actor_list"
                        st.list_count = 0
                    elif st.stage == "opt_actor_txt":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_actor_cls"]
                        st.next_stage = "enum_actor_cls"
                    elif st.stage == "opt_cond":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_dl_open"]
                        st.next_stage = "opt_dl_txt"
                    elif st.stage == "opt_dl_txt":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_dl_kind"]
                        st.next_stage = "enum_dl_kind"
                    else:
                        if st.dl_kind == "relative":
                            st.stage = "fixed"
                            st.target = _FIXED_KEYS["k_dl_rel_end"]
                            st.next_stage = "fixed_xref"
                        else:
                            st.stage = "fixed"
                            st.target = "}"
                            st.next_stage = "fixed_xref"
                    continue
                if st.buf == ':"':
                    st.buf = ""
                    if st.stage == "opt_eff":
                        st.stage = "date_eff"
                    elif st.stage == "opt_actor_txt":
                        st.stage = "str_actor_txt"
                        st.str_min, st.str_max = 2, 96
                    elif st.stage == "opt_cond":
                        st.stage = "str_cond"
                        st.str_min, st.str_max = 4, 160
                    elif st.stage == "opt_dl_txt":
                        st.stage = "str_dl_txt"
                        st.str_min, st.str_max = 3, 96
                    else:
                        st.stage = "str_dl_anchor"
                        st.str_min, st.str_max = 3, 96
                    continue
                return

            if st.stage == "after_actor_item":
                if st.buf == ',"':
                    st.buf = ""
                    st.stage = "enum_actor_list"
                    continue
                if st.buf == "]":
                    st.buf = ""
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_amend"]
                    st.next_stage = "opt_amend_list"
                    st.list_count = 0
                    continue
                return

            if st.stage in ("opt_amend_list", "opt_xref_list"):
                if st.buf == ":[]":
                    st.buf = ""
                    if st.stage == "opt_amend_list":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_obs"]
                        st.next_stage = "enum_ob_type"
                    else:
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_ev"]
                        st.next_stage = "str_ev"
                        st.str_min, st.str_max = 6, 420
                    continue
                if st.buf == ':["':
                    st.buf = ""
                    st.stage = "str_amend_item" if st.stage == "opt_amend_list" else "str_xref_item"
                    st.str_min, st.str_max = 4, 64
                    continue
                return

            if st.stage in ("after_amend_item", "after_xref_item"):
                if st.buf == ',"':
                    st.buf = ""
                    st.stage = (
                        "str_amend_item" if st.stage == "after_amend_item" else "str_xref_item"
                    )
                    st.str_min, st.str_max = 4, 64
                    continue
                if st.buf == "]":
                    st.buf = ""
                    if st.stage == "after_amend_item":
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_obs"]
                        st.next_stage = "enum_ob_type"
                    else:
                        st.stage = "fixed"
                        st.target = _FIXED_KEYS["k_ev"]
                        st.next_stage = "str_ev"
                        st.str_min, st.str_max = 6, 420
                    continue
                return

            if st.stage == "int_dl_amt":
                if st.buf.endswith(","):
                    st.buf = ""
                    st.stage = "fixed"
                    st.target = _FIXED_KEYS["k_dl_rel_unit"][1:]
                    st.next_stage = "enum_dl_unit"
                    continue
                return

            if st.stage == "fixed_xref":
                st.stage = "fixed"
                st.target = _FIXED_KEYS["k_xref"]
                st.next_stage = "opt_xref_list"
                st.list_count = 0
                continue

            return

    def _allowed_ids_for_state(self, st: _SeqState, rem_steps: int) -> torch.Tensor:
        if st.stage == "done":
            return torch.tensor([self.eos_token_id], dtype=torch.long)
        if st.stage == "fixed":
            return self.idx.allowed_for_target_suffix(st.target[len(st.buf) :])
        if st.stage.startswith("enum_"):
            return self.idx.allowed_for_enum(st.enum_opts, st.buf)
        if st.stage in ("opt_eff", "opt_actor_txt", "opt_cond", "opt_dl_txt", "opt_dl_anchor"):
            return self.idx.allowed_for_enum((":null", ':"'), st.buf)
        if st.stage in ("opt_amend_list", "opt_xref_list"):
            return self.idx.allowed_for_enum((":[]", ':["'), st.buf)
        if st.stage == "after_actor_item":
            if st.list_count >= 2 or rem_steps < 170:
                return self.idx.rbracket_tensor
            return self.idx.allowed_for_enum((',"', "]"), st.buf)
        if st.stage in ("after_amend_item", "after_xref_item"):
            if st.list_count >= 1 or rem_steps < 130:
                return self.idx.rbracket_tensor
            return self.idx.allowed_for_enum((',"', "]"), st.buf)
        if st.stage in ("date_issue", "date_eff", "date_dl_on"):
            return self.idx.allowed_for_date_prefix(st.buf)
        if st.stage == "int_dl_amt":
            if not st.buf:
                return self.idx.single_digit_tensor
            if len(st.buf) >= 3 or rem_steps < 60:
                return self.idx.comma_tensor
            return torch.cat([self.idx.single_digit_tensor, self.idx.comma_tensor])
        # Free-text string states with stage-aware budget reserve so root ']}' always closes.
        reserve = 12
        if st.stage in ("str_circ", "str_amend_item"):
            reserve = 145
        elif st.stage == "str_actor_txt":
            reserve = 125
        elif st.stage == "str_action":
            reserve = 95
        elif st.stage in ("str_cond", "str_dl_txt", "str_dl_anchor"):
            reserve = 65
        elif st.stage == "str_xref_item":
            reserve = 50
        force_close = len(st.buf) >= st.str_max or (rem_steps <= reserve and len(st.buf) >= 1)
        if force_close:
            return self.idx.quote_tensor
        if len(st.buf) >= st.str_min:
            return self.idx.str_safe_plus_quote_tensor
        return self.idx.str_safe_tensor

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_sz = input_ids.shape[0]
        if not self._states:
            self._states = [_SeqState() for _ in range(batch_sz)]

        gen_len = input_ids.shape[1] - self.prompt_width
        rem_steps = max(1, self.max_new_tokens - gen_len)
        if gen_len > 0:
            last_tokens = input_ids[:, -1].tolist()
            for row_i, tid in enumerate(last_tokens):
                if not self._states[row_i].done:
                    piece = self.idx.pieces[int(tid)] if int(tid) < len(self.idx.pieces) else ""
                    if piece:
                        self._advance_state(self._states[row_i], piece)

        masked = torch.full_like(scores, -1e9)
        device = scores.device
        vocab_n = scores.shape[1]
        if self._eos_dev is None or self._eos_dev.device != device:
            self._eos_dev = torch.tensor([self.eos_token_id], dtype=torch.long, device=device)
        for row_i, st in enumerate(self._states):
            allowed = self._allowed_ids_for_state(st, rem_steps)
            if allowed.numel() > 256:
                dense_m = self._dense_mask(allowed, device, scores.dtype, vocab_n)
                masked[row_i] = scores[row_i] + dense_m
            else:
                allowed_dev = (
                    self._eos_dev if allowed.numel() == 0 else self._to_dev(allowed, device)
                )
                masked[row_i, allowed_dev] = scores[row_i, allowed_dev]
        return cast(torch.FloatTensor, masked)
