from __future__ import absolute_import, division, print_function

import logging
import os
import random
import re
import threading
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message=".*pynvml.*")

import numpy as np
import pandas as pd
import torch
from torch.nn import CrossEntropyLoss, MSELoss
from torch.optim import AdamW
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset
from tqdm import trange
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from transformers.optimization import get_linear_schedule_with_warmup

from finbert.utils import *

logger = logging.getLogger(__name__)

_TOKENIZER_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_CACHED_TOKENIZERS = {}

# Common financial abbreviations that should not trigger sentence splits
_ABBREV_PATTERN = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|Inc|Corp|Ltd|Co|PLC|LLC|vs|etc|e\.g|i\.e|U\.S|U\.K|E\.U|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|No|Vol|Est|Approx|Fig|St|Mt)\.",
    re.IGNORECASE,
)


def split_sentences(text, use_nltk=False):
    """Split financial text into clean sentences safely without crashing on missing NLTK data.

    Respects financial numbers ($1.5B, EUR86.4m, 58.70), tickers, and common abbreviations.
    """
    if not text or not isinstance(text, str):
        return []

    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    if use_nltk:
        try:
            from nltk.tokenize import sent_tokenize

            raw_sents = sent_tokenize(cleaned)
            return [s.strip() for s in raw_sents if s and s.strip()]
        except (LookupError, OSError, ImportError):
            pass

    # Fast, financial-aware sentence splitter (handles line breaks & punctuation safely)
    sentences = []
    for paragraph in re.split(r"\n+", cleaned):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        # Protect abbreviations temporarily
        protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), paragraph)
        # Split on sentence-ending punctuation followed by whitespace and a likely sentence start
        parts = re.split(r'(?<=[.!?])["\')\]]*\s+(?=[A-Z0-9"\'\(\[\$€£¥])', protected)
        for part in parts:
            restored = part.replace("<DOT>", ".").strip()
            if restored:
                sentences.append(restored)

    return sentences


def get_tokenizer(model_name_or_path="ProsusAI/finbert"):
    """Lazy-load and cache a fast Hugging Face tokenizer (offline-first to avoid startup network lag)."""
    with _TOKENIZER_LOCK:
        if model_name_or_path in _CACHED_TOKENIZERS:
            return _CACHED_TOKENIZERS[model_name_or_path]

        candidates = [model_name_or_path]
        if model_name_or_path != "bert-base-uncased":
            candidates.append("bert-base-uncased")

        # 1. Try local cache first (instant, zero network calls)
        for candidate in candidates:
            try:
                tok = AutoTokenizer.from_pretrained(candidate, local_files_only=True)
                _CACHED_TOKENIZERS[model_name_or_path] = tok
                return tok
            except Exception:
                continue

        # 2. Fall back to downloading from Hugging Face Hub
        for candidate in candidates:
            try:
                tok = AutoTokenizer.from_pretrained(candidate)
                _CACHED_TOKENIZERS[model_name_or_path] = tok
                return tok
            except Exception:
                continue

        raise RuntimeError(f"Unable to load tokenizer for '{model_name_or_path}'.")


class Config(object):
    """The configuration class for training."""

    def __init__(
        self,
        data_dir,
        bert_model,
        model_dir,
        max_seq_length=128,
        train_batch_size=32,
        eval_batch_size=32,
        learning_rate=5e-5,
        num_train_epochs=10.0,
        warm_up_proportion=0.1,
        no_cuda=False,
        do_lower_case=True,
        seed=42,
        local_rank=-1,
        gradient_accumulation_steps=1,
        fp16=False,
        output_mode="classification",
        discriminate=True,
        gradual_unfreeze=True,
        encoder_no=12,
        base_model="bert-base-uncased",
    ):
        self.data_dir = data_dir
        self.bert_model = bert_model
        self.model_dir = model_dir
        self.do_lower_case = do_lower_case
        self.max_seq_length = max_seq_length
        self.train_batch_size = train_batch_size
        self.local_rank = local_rank
        self.eval_batch_size = eval_batch_size
        self.learning_rate = learning_rate
        self.num_train_epochs = num_train_epochs
        self.warm_up_proportion = warm_up_proportion
        self.no_cuda = no_cuda
        self.seed = seed
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.output_mode = output_mode
        self.fp16 = fp16
        self.discriminate = discriminate
        self.gradual_unfreeze = gradual_unfreeze
        self.encoder_no = encoder_no
        self.base_model = base_model


class FinBert(object):
    """The main class for FinBERT training and evaluation."""

    def __init__(self, config):
        self.config = config

    def prepare_model(self, label_list):
        self.processors = {"finsent": FinSentProcessor}
        self.num_labels_task = {"finsent": len(label_list)}

        if self.config.local_rank == -1 or self.config.no_cuda:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() and not self.config.no_cuda else "cpu"
            )
            self.n_gpu = torch.cuda.device_count()
        else:
            torch.cuda.set_device(self.config.local_rank)
            self.device = torch.device("cuda", self.config.local_rank)
            self.n_gpu = 1
            torch.distributed.init_process_group(backend="nccl")

        logger.info(
            "device: %s n_gpu: %s, distributed training: %s, 16-bits training: %s",
            self.device,
            self.n_gpu,
            bool(self.config.local_rank != -1),
            self.config.fp16,
        )

        if self.config.gradient_accumulation_steps < 1:
            raise ValueError(
                f"Invalid gradient_accumulation_steps parameter: {self.config.gradient_accumulation_steps}, should be >= 1"
            )

        self.config.train_batch_size = (
            self.config.train_batch_size // self.config.gradient_accumulation_steps
        )

        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if self.n_gpu > 0:
            torch.cuda.manual_seed_all(self.config.seed)

        if os.path.exists(self.config.model_dir) and os.listdir(self.config.model_dir):
            raise ValueError(
                f"Output directory ({self.config.model_dir}) already exists and is not empty."
            )
        os.makedirs(self.config.model_dir, exist_ok=True)

        self.processor = self.processors["finsent"]()
        self.num_labels = len(label_list)
        self.label_list = label_list
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model, do_lower_case=self.config.do_lower_case
        )

    def get_data(self, phase):
        self.num_train_optimization_steps = None
        examples = self.processor.get_examples(self.config.data_dir, phase)
        self.num_train_optimization_steps = (
            int(
                len(examples)
                / self.config.train_batch_size
                / self.config.gradient_accumulation_steps
            )
            * self.config.num_train_epochs
        )

        if phase == "train":
            train = pd.read_csv(
                os.path.join(self.config.data_dir, "train.csv"), sep="\t", index_col=False
            )
            labels = self.label_list
            class_weights = [
                train.shape[0] / max(1, train[train.label == label].shape[0]) for label in labels
            ]
            self.class_weights = torch.tensor(class_weights, dtype=torch.float)

        return examples

    def create_the_model(self):
        model = self.config.bert_model
        model.to(self.device)

        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        lr = self.config.learning_rate
        dft_rate = 1.2

        if self.config.discriminate:
            encoder_params = []
            for i in range(12):
                encoder_decay = {
                    "params": [
                        p
                        for n, p in list(model.bert.encoder.layer[i].named_parameters())
                        if not any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.01,
                    "lr": lr / (dft_rate ** (12 - i)),
                }
                encoder_nodecay = {
                    "params": [
                        p
                        for n, p in list(model.bert.encoder.layer[i].named_parameters())
                        if any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.0,
                    "lr": lr / (dft_rate ** (12 - i)),
                }
                encoder_params.append(encoder_decay)
                encoder_params.append(encoder_nodecay)

            optimizer_grouped_parameters = [
                {
                    "params": [
                        p
                        for n, p in list(model.bert.embeddings.named_parameters())
                        if not any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.01,
                    "lr": lr / (dft_rate**13),
                },
                {
                    "params": [
                        p
                        for n, p in list(model.bert.embeddings.named_parameters())
                        if any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.0,
                    "lr": lr / (dft_rate**13),
                },
                {
                    "params": [
                        p
                        for n, p in list(model.bert.pooler.named_parameters())
                        if not any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.01,
                    "lr": lr,
                },
                {
                    "params": [
                        p
                        for n, p in list(model.bert.pooler.named_parameters())
                        if any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.0,
                    "lr": lr,
                },
                {
                    "params": [
                        p
                        for n, p in list(model.classifier.named_parameters())
                        if not any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.01,
                    "lr": lr,
                },
                {
                    "params": [
                        p
                        for n, p in list(model.classifier.named_parameters())
                        if any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.0,
                    "lr": lr,
                },
            ]
            optimizer_grouped_parameters.extend(encoder_params)
        else:
            param_optimizer = list(model.named_parameters())
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in param_optimizer if not any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.01,
                },
                {
                    "params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
                    "weight_decay": 0.0,
                },
            ]

        self.num_warmup_steps = int(
            float(self.num_train_optimization_steps) * self.config.warm_up_proportion
        )
        self.optimizer = AdamW(optimizer_grouped_parameters, lr=self.config.learning_rate)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.num_warmup_steps,
            num_training_steps=self.num_train_optimization_steps,
        )
        return model

    def get_loader(self, examples, phase):
        features = convert_examples_to_features(
            examples,
            self.label_list,
            self.config.max_seq_length,
            self.tokenizer,
            self.config.output_mode,
        )

        logger.info("***** Loading data *****")
        logger.info("  Num examples = %d", len(examples))
        logger.info("  Batch size = %d", self.config.train_batch_size)
        logger.info("  Num steps = %d", self.num_train_optimization_steps)

        all_input_ids = torch.tensor([f.input_ids for f in features], dtype=torch.long)
        all_attention_mask = torch.tensor([f.attention_mask for f in features], dtype=torch.long)
        all_token_type_ids = torch.tensor([f.token_type_ids for f in features], dtype=torch.long)

        if self.config.output_mode == "classification":
            all_label_ids = torch.tensor([f.label_id for f in features], dtype=torch.long)
        else:
            all_label_ids = torch.tensor([f.label_id for f in features], dtype=torch.float)

        try:
            all_agree_ids = torch.tensor([f.agree for f in features], dtype=torch.long)
        except Exception:
            all_agree_ids = torch.tensor([0 for _ in features], dtype=torch.long)

        data = TensorDataset(
            all_input_ids, all_attention_mask, all_token_type_ids, all_label_ids, all_agree_ids
        )
        my_sampler = RandomSampler(data) if phase == "train" else SequentialSampler(data)
        return DataLoader(data, sampler=my_sampler, batch_size=self.config.train_batch_size)

    def train(self, train_examples, model):
        validation_examples = self.get_data("validation")
        global_step = 0
        self.validation_losses = []

        train_dataloader = self.get_loader(train_examples, "train")
        step_number = max(1, len(train_dataloader))
        scaler = torch.amp.GradScaler("cuda", enabled=self.config.fp16 and self.device.type == "cuda")

        i = 0
        best_model = 0
        for _ in trange(int(self.config.num_train_epochs), desc="Epoch"):
            model.train()
            tr_loss = 0.0
            nb_tr_examples, nb_tr_steps = 0, 0

            for step, batch in enumerate(tqdm(train_dataloader, desc="Iteration")):
                if self.config.gradual_unfreeze and i == 0:
                    for param in model.bert.parameters():
                        param.requires_grad = False

                if step % max(1, step_number // 3) == 0:
                    i += 1

                if self.config.gradual_unfreeze and 1 < i < self.config.encoder_no:
                    for k in range(i - 1):
                        try:
                            for param in model.bert.encoder.layer[
                                self.config.encoder_no - 1 - k
                            ].parameters():
                                param.requires_grad = True
                        except Exception:
                            pass

                if self.config.gradual_unfreeze and i > self.config.encoder_no + 1:
                    for param in model.bert.embeddings.parameters():
                        param.requires_grad = True

                batch = tuple(t.to(self.device) for t in batch)
                input_ids, attention_mask, token_type_ids, label_ids, agree_ids = batch
                weights = self.class_weights.to(self.device)

                with torch.amp.autocast(
                    "cuda", enabled=self.config.fp16 and self.device.type == "cuda"
                ):
                    logits = model(input_ids, attention_mask, token_type_ids)[0]
                    if self.config.output_mode == "classification":
                        loss_fct = CrossEntropyLoss(weight=weights)
                        loss = loss_fct(logits.view(-1, self.num_labels), label_ids.view(-1))
                    else:
                        loss_fct = MSELoss()
                        loss = loss_fct(logits.view(-1), label_ids.view(-1))

                    if self.config.gradient_accumulation_steps > 1:
                        loss = loss / self.config.gradient_accumulation_steps

                scaler.scale(loss).backward()

                tr_loss += loss.item()
                nb_tr_examples += input_ids.size(0)
                nb_tr_steps += 1
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(self.optimizer)
                    scaler.update()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    global_step += 1

            validation_loader = self.get_loader(validation_examples, phase="eval")
            model.eval()
            valid_loss = 0.0
            nb_valid_steps = 0

            for input_ids, attention_mask, token_type_ids, label_ids, agree_ids in tqdm(
                validation_loader, desc="Validating"
            ):
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                token_type_ids = token_type_ids.to(self.device)
                label_ids = label_ids.to(self.device)

                with torch.no_grad():
                    logits = model(input_ids, attention_mask, token_type_ids)[0]
                    if self.config.output_mode == "classification":
                        loss_fct = CrossEntropyLoss(weight=self.class_weights.to(self.device))
                        tmp_valid_loss = loss_fct(
                            logits.view(-1, self.num_labels), label_ids.view(-1)
                        )
                    else:
                        loss_fct = MSELoss()
                        tmp_valid_loss = loss_fct(logits.view(-1), label_ids.view(-1))

                    valid_loss += tmp_valid_loss.mean().item()
                    nb_valid_steps += 1

            valid_loss = valid_loss / max(1, nb_valid_steps)
            self.validation_losses.append(valid_loss)
            print(f"Validation losses: {self.validation_losses}")

            if valid_loss == min(self.validation_losses):
                prev_tmp = os.path.join(str(self.config.model_dir), f"temporary{best_model}")
                if os.path.exists(prev_tmp):
                    os.remove(prev_tmp)
                curr_tmp = os.path.join(str(self.config.model_dir), f"temporary{i}")
                torch.save({"epoch": str(i), "state_dict": model.state_dict()}, curr_tmp)
                best_model = i

        best_tmp = os.path.join(str(self.config.model_dir), f"temporary{best_model}")
        checkpoint = torch.load(best_tmp, map_location=self.device)
        model.load_state_dict(checkpoint["state_dict"])
        model_to_save = model.module if hasattr(model, "module") else model
        model_to_save.save_pretrained(str(self.config.model_dir))
        self.tokenizer.save_pretrained(str(self.config.model_dir))
        if os.path.exists(best_tmp):
            os.remove(best_tmp)
        return model

    def evaluate(self, model, examples):
        eval_loader = self.get_loader(examples, phase="eval")

        logger.info("***** Running evaluation ***** ")
        logger.info("  Num examples = %d", len(examples))
        logger.info("  Batch size = %d", self.config.eval_batch_size)

        model.eval()
        predictions, labels, agree_levels = [], [], []

        for input_ids, attention_mask, token_type_ids, label_ids, agree_ids in tqdm(
            eval_loader, desc="Testing"
        ):
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            token_type_ids = token_type_ids.to(self.device)

            with torch.no_grad():
                logits = model(input_ids, attention_mask, token_type_ids)[0]
                np_logits = logits.cpu().numpy()

                for agree_id in agree_ids:
                    agree_levels.append(agree_id.item())
                for label_id in label_ids:
                    labels.append(label_id.item())
                for pred in np_logits:
                    predictions.append(pred)

        return pd.DataFrame(
            {"predictions": predictions, "labels": labels, "agree_levels": agree_levels}
        )


def predict(
    text,
    model,
    write_to_csv=False,
    path=None,
    use_gpu=None,
    gpu_name="cuda:0",
    batch_size=32,
    max_length=256,
    use_fp16=True,
    tokenizer_override=None,
):
    """
    Predict financial sentiment for sentences in `text`.

    Optimized for modern hardware:
    - Auto-detects CUDA GPU when `use_gpu=None` (RTX / CUDA accelerated with FP16 autocast).
    - Fast Rust tokenization with dynamic padding and up to 512 tokens (default 256 vs legacy 64).
    - Thread-safe inference lock, empty-input safety, and UTF-8 CSV export.
    - 100% backward-compatible with original ProsusAI/finBERT DataFrame schema:
      columns = ['sentence', 'logit', 'prediction', 'sentiment_score'].
    """
    sentences = split_sentences(text)
    if not sentences:
        empty_df = pd.DataFrame(columns=["sentence", "logit", "prediction", "sentiment_score"])
        if write_to_csv and path:
            empty_df.to_csv(path, sep=",", index=False, encoding="utf-8")
        return empty_df

    if use_gpu is None:
        use_gpu = torch.cuda.is_available()

    device = torch.device(gpu_name if (use_gpu and torch.cuda.is_available()) else "cpu")
    logger.info("Using device: %s (fp16=%s, max_length=%d)", device, use_fp16 and device.type == "cuda", max_length)

    tok = tokenizer_override or get_tokenizer(
        getattr(getattr(model, "config", None), "_name_or_path", "ProsusAI/finbert")
        or "ProsusAI/finbert"
    )

    id2label = getattr(getattr(model, "config", None), "id2label", None) or {
        0: "positive",
        1: "negative",
        2: "neutral",
    }
    label_dict = {int(k): str(v).lower() for k, v in id2label.items()}

    # Identify positive and negative indices dynamically for full model-config safety
    pos_idx = next((k for k, v in label_dict.items() if v == "positive"), 0)
    neg_idx = next((k for k, v in label_dict.items() if v == "negative"), 1)
    neu_idx = next((k for k, v in label_dict.items() if v == "neutral"), 2)

    all_rows = []
    with _INFERENCE_LOCK:
        model.eval()
        # Only move model if it's not already on the target device
        try:
            current_device = next(model.parameters()).device
        except StopIteration:
            current_device = device
        if current_device != device:
            model.to(device)

        amp_enabled = bool(use_fp16 and device.type == "cuda")
        with torch.inference_mode():
            for batch in chunks(sentences, batch_size):
                encoded = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=min(int(max_length), 512),
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}

                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.float16):
                    outputs = model(**encoded)
                    logits = outputs.logits

                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()

                for sentence, prob_vec in zip(batch, probs):
                    # Always normalize logit order to [positive, negative, neutral]
                    ordered = np.array(
                        [prob_vec[pos_idx], prob_vec[neg_idx], prob_vec[neu_idx]],
                        dtype=np.float64,
                    )
                    pred_idx = int(np.argmax(prob_vec))
                    sentiment_score = float(prob_vec[pos_idx] - prob_vec[neg_idx])
                    all_rows.append(
                        {
                            "sentence": sentence,
                            "logit": ordered,
                            "prediction": label_dict.get(pred_idx, "neutral"),
                            "sentiment_score": sentiment_score,
                        }
                    )

    result = pd.DataFrame(all_rows, columns=["sentence", "logit", "prediction", "sentiment_score"])
    if write_to_csv and path:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        result.to_csv(path, sep=",", index=False, encoding="utf-8")

    return result
