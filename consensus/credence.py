"""
Credence elicitation via exact logprob readout over a two-digit answer.

Instead of sampling text and regex-parsing a number, we score the model's
distribution over the answers 00..99 and take the expectation. This yields a
CONTINUOUS, DETERMINISTIC credence in [0,1]: no parse failures, no sampling
noise contaminating the fitted update operator.

The readout must match how the tokenizer splits numbers, so there are three
modes, chosen automatically:

  factorized   digits are single tokens and "35" is two tokens (Qwen, Gemma).
               P(d1,d2) = P(d1 | prompt) * P(d2 | prompt, d1) from one batched
               forward pass over the 10 sequences {prompt + d1}:
                   logits[:, -2, :] -> P(d1 | prompt)      (identical across 10)
                   logits[:, -1, :] -> P(d2 | prompt, d1)  (one row per d1)
  factorized   as above but the tokenizer encodes a digit as [PREFIX, digit]
   +prefix     (SentencePiece "▁", e.g. Mistral). Whether the model
               actually emits PREFIX first is resolved empirically on the first
               read by comparing P(PREFIX) against sum P(digits) at the answer
               position, and the sequences become {prompt + PREFIX + d1}.
  direct       every string "00".."99" is a single token (Llama-3 family).
               P(dd) is read from one position of the bare prompt, so only one
               sequence per probe is needed.

Both digit distributions are renormalised over the digit tokens and the expected
two-digit answer is divided by 99, so the answers 00..99 map onto [0, 1].
"""
import torch, torch.nn.functional as F

DIGITS = [str(d) for d in range(10)]
PAIRS = [f"{n:02d}" for n in range(100)]


class CredenceReader:
    def __init__(self, model, tokenizer, device="cuda", mode="auto"):
        self.model, self.tok, self.device = model, tokenizer, device
        enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
        one = [enc(d) for d in DIGITS]
        two = [enc(p) for p in PAIRS]
        if mode == "auto":
            if all(len(t) == 1 for t in two):
                mode = "direct"
            elif all(len(t) == 1 for t in one):
                mode = "factorized"
            elif all(len(t) == 2 and t[0] == one[0][0] for t in one):
                mode = "factorized_prefix"
            else:
                raise ValueError(f"unsupported number tokenization: digits={one}")
        self.mode = mode
        self.prefix_ids = []
        self.last_mass = []        # per probe: P(model answers with a two-digit number)
        if mode == "direct":
            self.pair_ids = torch.tensor([t[0] for t in two], device=device)
        elif mode == "factorized":
            assert all(len(t) == 1 for t in one), f"digits not single tokens: {one}"
            self.digit_ids = torch.tensor([t[0] for t in one], device=device)
        elif mode == "factorized_prefix":
            self.digit_ids = torch.tensor([t[-1] for t in one], device=device)
            self._prefix_candidate = one[0][0]
            self.prefix_ids = None                   # resolved on first read
        else:
            raise ValueError(mode)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _ids(enc):
        """Normalize apply_chat_template output (list | BatchEncoding | tensor)
        to a flat list[int]; transformers>=5 returns a BatchEncoding."""
        if hasattr(enc, "input_ids"):
            enc = enc.input_ids
        if hasattr(enc, "tolist"):
            enc = enc.tolist()
        while isinstance(enc, (list, tuple)) and len(enc) == 1 and isinstance(enc[0], (list, tuple)):
            enc = enc[0]
        return list(enc)

    def _render(self, messages):
        """Chat template -> token ids. Falls back to folding `system` into the
        first user turn for templates (e.g. Gemma) that reject a system role."""
        try:
            return self._ids(self.tok.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True))
        except Exception:
            msgs, sys_txt = [], ""
            for m in messages:
                if m["role"] == "system":
                    sys_txt = m["content"] + "\n\n"
                else:
                    c = m["content"]
                    if sys_txt and m["role"] == "user":
                        c, sys_txt = sys_txt + c, ""
                    msgs.append({"role": m["role"], "content": c})
            return self._ids(self.tok.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=True))

    def _batch(self, seqs):
        L = max(len(x) for x in seqs)
        pad = self.tok.pad_token_id
        inp = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, x in enumerate(seqs):               # LEFT padding
            inp[i, L - len(x):] = torch.tensor(x)
            att[i, L - len(x):] = 1
        inp, att = inp.to(self.device), att.to(self.device)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        return inp, att, pos

    def _last_logits(self, seqs, keep):
        inp, att, pos = self._batch(seqs)
        # Only the final `keep` positions are ever read; computing logits for
        # the whole sequence would allocate B*L*|V| floats (GBs at |V|~152k).
        try:
            # use_cache=False: a single forward pass never reuses the KV cache, and
            # for large-KV models (Gemma-2-9B) the unused cache alone is ~6 GB
            lg = self.model(input_ids=inp, attention_mask=att, position_ids=pos,
                            logits_to_keep=keep, use_cache=False).logits
        except TypeError:
            lg = self.model(input_ids=inp, attention_mask=att, position_ids=pos,
                            use_cache=False).logits[:, -keep:, :]
        return lg[:, -keep:, :].float()

    @torch.no_grad()
    def _resolve_prefix(self, prompt):
        """Does the model emit the SentencePiece prefix before the first digit?"""
        lg = self._last_logits([prompt], 1)[0, -1]
        p = F.softmax(lg, -1)
        p_pre, p_dig = float(p[self._prefix_candidate]), float(p[self.digit_ids].sum())
        self.prefix_ids = [self._prefix_candidate] if p_pre > p_dig else []
        self.prefix_decision = dict(p_prefix=p_pre, p_digits=p_dig,
                                    use_prefix=bool(self.prefix_ids))
        print(f"[credence] prefix resolution: P(prefix)={p_pre:.3f} "
              f"sum P(digits)={p_dig:.3f} -> prefix_ids={self.prefix_ids}", flush=True)

    # ------------------------------------------------------------------- read
    @torch.no_grad()
    def read(self, conversations, batch_probes=8):
        """conversations: list of message-lists. Returns list of credences in [0,1]."""
        prompts = [self._render(c) for c in conversations]
        if self.mode == "factorized_prefix" and self.prefix_ids is None:
            self._resolve_prefix(prompts[0])
        return (self._read_direct(prompts, batch_probes) if self.mode == "direct"
                else self._read_factorized(prompts, batch_probes))

    def _read_direct(self, prompts, batch_probes):
        out, self.last_mass = [], []
        vals = torch.arange(100, device=self.device, dtype=torch.float)
        for s in range(0, len(prompts), batch_probes * 10):   # 1 seq per probe
            chunk = prompts[s:s + batch_probes * 10]
            lg = self._last_logits(chunk, 1)[:, -1, :]
            full = F.softmax(lg, -1)
            self.last_mass.extend(full[:, self.pair_ids].sum(-1).tolist())
            p = F.softmax(F.log_softmax(lg, -1)[:, self.pair_ids], -1)   # (n,100)
            out.extend((p @ vals / 99.0).tolist())
        return out

    def _read_factorized(self, prompts, batch_probes):
        out, self.last_mass = [], []
        pre = list(self.prefix_ids)
        keep = 3 if pre else 2          # with a prefix we also read P(prefix | ctx)
        for s in range(0, len(prompts), batch_probes):
            chunk = prompts[s:s + batch_probes]
            seqs = [p + pre + [int(self.digit_ids[d])] for p in chunk for d in range(10)]
            logits = self._last_logits(seqs, keep)
            n = len(chunk)
            lp1 = F.log_softmax(logits[:, -2, :], -1)[:, self.digit_ids]  # P(d1)
            lp2 = F.log_softmax(logits[:, -1, :], -1)[:, self.digit_ids]  # P(d2|d1)
            # mass the model puts on answering numerically at all
            m1 = F.softmax(logits[:, -2, :], -1)[:, self.digit_ids].sum(-1)   # sum P(d1)
            if pre:
                m1 = m1 * F.softmax(logits[:, -3, :], -1)[:, pre[0]]           # x P(prefix)
            for k in range(n):
                rows = slice(k * 10, (k + 1) * 10)
                self.last_mass.append(float(m1[rows][0]))
                p1 = F.softmax(lp1[rows][0], -1)            # (10,) shared prefix
                p2 = F.softmax(lp2[rows], -1)               # (10,10) row=d1
                joint = p1[:, None] * p2                    # P(d1,d2)
                vals = (torch.arange(10, device=self.device)[:, None] * 10
                        + torch.arange(10, device=self.device)[None, :])
                out.append(float((joint * vals).sum() / 99.0))
        return out
