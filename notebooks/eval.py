"""Score the released adapter on held-out test set A.

Written to run as a single Kaggle cell (GPU recommended; ~25 min for 500 rows
on the 2B). Point RUNS at a local path to run anywhere.

Two guards matter here. remap_adapter() copies LoRA weights in by hand because
Adaption exports keys under `model.language_model.*` while the loaded model
expects `model.*` -- PEFT skips the mismatch silently and leaves lora_B at its
zero init, which produces eval numbers byte-identical to the base model. The
`assert delta > 0` then proves the attached adapter actually changes the
logits before a single row is scored.
"""
import csv, re, random, collections, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file

# Kaggle ships torchao 0.10 while peft demands >0.16 and *raises* rather than
# returning False. We never use torchao; disable the probe on both references.
import peft.import_utils as _iu
import peft.tuners.lora.torchao as _lt
_iu.is_torchao_available = lambda: False
_lt.is_torchao_available = lambda: False

IN_PATH = "/kaggle/input/datasets/aaloksingh11/test-a-ground-truth-csv/test_A_ground_truth.csv"
BASE    = "/kaggle/input/datasets/aaloksingh11"

RUNS = {
    "hydra-2b-adapted": f"{BASE}/hydra-2b/hydra-2b-adapted",
}

MODEL_ID = "Qwen/Qwen3.5-2B"
SAMPLE_N = 500
MAX_NEW_TOKENS = 48
SYSTEM_PROMPT = (
    "Classify the market regime as exactly one of TREND, RANGE, or CRISIS. "
    "Reply in this format only, with no preamble and no reasoning:\n"
    "REGIME: <label>\n"
    "ROUTE: <trend_momentum|mean_reversion|cash>\n"
    "WHY: <one sentence>"
)

_CACHE = {}


def remap_adapter(mdl, name, path):
    sd = load_file(f"{path}/adapter_model.safetensors")
    params = dict(mdl.named_parameters())
    n = 0
    with torch.no_grad():
        for k, v in sd.items():
            tgt = k.replace("model.language_model.", "model.").replace(".weight", f".{name}.weight")
            p = params.get(tgt)
            if p is not None:
                p.copy_(v.to(dtype=p.dtype, device=p.device))
                n += 1
    assert n == len(sd), f"{name}: remapped only {n}/{len(sd)} tensors"
    print(f"  {name}: remapped {n}/{len(sd)} tensors")


def load_base():
    if "model" not in _CACHE:
        print(f"Loading {MODEL_ID} (once) ...")
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        mdl = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        from peft import PeftModel
        names = list(RUNS)
        mdl = PeftModel.from_pretrained(mdl, RUNS[names[0]], adapter_name=names[0])
        remap_adapter(mdl, names[0], RUNS[names[0]])
        for name in names[1:]:
            mdl.load_adapter(RUNS[name], adapter_name=name)
            remap_adapter(mdl, name, RUNS[name])
        mdl.eval()
        try:
            tok.apply_chat_template([{"role": "user", "content": "x"}],
                                    tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
            no_think = True
        except TypeError:
            no_think = False
        print(f"Device: {mdl.device} | adapters: {list(mdl.peft_config)} | no_think: {no_think}")
        _CACHE.update(model=mdl, tok=tok, no_think=no_think)
    return _CACHE["model"], _CACHE["tok"], _CACHE["no_think"]


def build_text(tok, no_think, prompt):
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}]
    kw = {"tokenize": False, "add_generation_prompt": True}
    if no_think:
        kw["enable_thinking"] = False
    return tok.apply_chat_template(messages, **kw)


def calculate_metrics(y_true, y_pred):
    """Accuracy, macro-F1 and CRISIS recall. UNKNOWN predictions count as wrong."""
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    f1s, crisis_recall = [], 0.0
    for c in ['TREND', 'RANGE', 'CRISIS']:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        rec = tp / (tp + fn) if tp + fn else 0.0
        pre = tp / (tp + fp) if tp + fp else 0.0
        f1s.append(2 * pre * rec / (pre + rec) if pre + rec else 0.0)
        print(f"  {c:<7} recall {rec:.2f}  precision {pre:.2f}  f1 {f1s[-1]:.2f}")
        if c == 'CRISIS':
            crisis_recall = rec
    return acc, sum(f1s) / len(f1s), crisis_recall


def load_rows():
    prompts, truths = [], []
    with open(IN_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            prompts.append(row['prompt'])
            truths.append(row['target_regime_30'])
    random.seed(42)
    idx = random.sample(range(len(prompts)), min(SAMPLE_N, len(prompts)))
    return [prompts[i] for i in idx], [truths[i] for i in idx]


def evaluate(name, prompts, truths, mdl, tok, no_think):
    mdl.set_adapter(name)

    inp = tok(build_text(tok, no_think, prompts[0]), return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        on = mdl(**inp).logits[0, -1].clone()
        with mdl.disable_adapter():
            off = mdl(**inp).logits[0, -1].clone()
    delta = (on - off).abs().max().item()
    assert delta > 0, f"{name}: adapter is a no-op"
    print(f"\nRUN: {name} | logit delta vs base: {delta:.3f}")

    preds = []
    for i, prompt in enumerate(prompts):
        inputs = tok(build_text(tok, no_think, prompt), return_tensors="pt").to(mdl.device)
        with torch.no_grad():
            out = mdl.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                               do_sample=False, pad_token_id=tok.eos_token_id)
        raw = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        resp = re.sub(r"<think>.*?(</think>|$)", "", raw, flags=re.DOTALL)
        m = re.search(r"REGIME:\s*(TREND|RANGE|CRISIS)", resp, re.IGNORECASE)
        preds.append(m.group(1).upper() if m else "UNKNOWN")
        if i == 0:
            print(f"--- row 0 ---\nRAW:\n{raw}\nPARSED: {preds[0]} | TRUE: {truths[0]}\n")
        elif (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(prompts)}")

    fmt = sum(1 for p in preds if p != "UNKNOWN") / len(preds) * 100
    acc, f1, cr = calculate_metrics(truths, preds)
    print(f"\n--- {name} ---")
    print(f"Accuracy {acc*100:.2f}% | Macro-F1 {f1:.2f} | CRISIS recall {cr*100:.2f}% | format {fmt:.1f}%")
    print(f"Spread: {dict(collections.Counter(preds))}")

    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    with open(f"test_A_{slug}_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "target_regime_30", "pred"])
        w.writerows(zip(prompts, truths, preds))

    return {"run": name, "acc": acc * 100, "f1": f1, "crisis": cr * 100, "fmt": fmt}


if __name__ == "__main__":
    prompts, truths = load_rows()
    dist = collections.Counter(truths)
    majority = max(dist.values()) / len(truths) * 100
    print(f"Test distribution: {dict(dist)} | majority: {majority:.2f}%\n")

    mdl, tok, no_think = load_base()
    results = [evaluate(n, prompts, truths, mdl, tok, no_think) for n in RUNS]

    PRIOR = [
        {"run": "majority class",        "acc": 43.20, "f1": 0.00, "crisis": 0.00,  "fmt": None},
        {"run": "2B base (no adapter)",  "acc": 53.00, "f1": 0.39, "crisis": 0.00,  "fmt": 100.0},
        {"run": "4B base (no adapter)",  "acc": 58.80, "f1": 0.45, "crisis": 3.30,  "fmt": 100.0},
        {"run": "LightGBM (7222 rows)",  "acc": 63.25, "f1": 0.61, "crisis": 55.97, "fmt": None},
        {"run": "4B 1ep r8 drop00",      "acc": 58.60, "f1": 0.45, "crisis": 3.30,  "fmt": 100.0},
        {"run": "4B 1ep r8 drop10",      "acc": 58.60, "f1": 0.45, "crisis": 3.30,  "fmt": 100.0},
        {"run": "4B 6ep r48 expanded",   "acc": 58.00, "f1": 0.53, "crisis": 26.37, "fmt": 100.0},
        {"run": "4B 2ep r32 seed",       "acc": 58.80, "f1": 0.56, "crisis": 45.05, "fmt": 100.0},
        {"run": "2B 2ep r32 v3 ablation","acc": 54.20, "f1": 0.40, "crisis": 0.00,  "fmt": 100.0},
    ]

    print("\n" + "=" * 76)
    print(f"{'run':<26} {'acc%':>7} {'macroF1':>8} {'CRISIS%':>8} {'fmt%':>6}")
    for r in PRIOR + results:
        f = f"{r['fmt']:>6.1f}" if r['fmt'] is not None else f"{'—':>6}"
        print(f"{r['run']:<26} {r['acc']:>7.2f} {r['f1']:>8.2f} {r['crisis']:>8.2f} {f}")
    print("=" * 76)
