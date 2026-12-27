"""Arena tasks, GPU-resident byte corpora, algorithmic probes, and BLiMP-Lite."""

from __future__ import annotations

import os
import random
import urllib.request
import zlib
from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np
import torch

# ==============================================================================
# BLiMP-Lite: 60 Clean English Minimal Pairs (10 per category x 6 categories)
# ==============================================================================
BLIMP_LITE_PAIRS: list[tuple[str, str, str]] = [
    # 1. Subject-Verb agreement (10)
    ("Subject-Verb", "The little dog runs fast.", "The little dog run fast."),
    ("Subject-Verb", "The happy cats play outside.", "The happy cats plays outside."),
    ("Subject-Verb", "Lily likes the red ball.", "Lily like the red ball."),
    ("Subject-Verb", "Two small birds sit on the tree.", "Two small birds sits on the tree."),
    ("Subject-Verb", "The boy is very happy today.", "The boy are very happy today."),
    ("Subject-Verb", "The children walk to the river.", "The children walks to the river."),
    ("Subject-Verb", "My sister reads a short book.", "My sister read a short book."),
    ("Subject-Verb", "Those brown horses run in the field.", "Those brown horses runs in the field."),
    ("Subject-Verb", "The tall frog jumps into the pond.", "The tall frog jump into the pond."),
    ("Subject-Verb", "Her friends were waiting at the gate.", "Her friends was waiting at the gate."),
    # 2. Pronouns (10)
    ("Pronouns", "Lily lost her yellow kite.", "Lily lost his yellow kite."),
    ("Pronouns", "Tom found his wooden key.", "Tom found her wooden key."),
    ("Pronouns", "Emma smiled because she was happy.", "Emma smiled because he was happy."),
    ("Pronouns", "Jack ran home because he was tired.", "Jack ran home because she was tired."),
    ("Pronouns", "The mother hugged her little child.", "The mother hugged his little child."),
    ("Pronouns", "The father held his heavy basket.", "The father held her heavy basket."),
    ("Pronouns", "Clara painted a bird and hung it up.", "Clara painted a bird and hung them up."),
    ("Pronouns", "The boys shared their warm bread.", "The boys shared his warm bread."),
    ("Pronouns", "Anna called out when she saw the fox.", "Anna called out when he saw the fox."),
    ("Pronouns", "Henry dropped his hat in the mud.", "Henry dropped her hat in the mud."),
    # 3. Tense consistency (10)
    ("Tense", "Yesterday Tom walked to the park.", "Yesterday Tom walks to the park."),
    ("Tense", "Once upon a time, a girl lived here.", "Once upon a time, a girl lives here."),
    ("Tense", "She opened the box and found a toy.", "She opened the box and find a toy."),
    ("Tense", "He jumped up and laughed loudly.", "He jumped up and laugh loudly."),
    ("Tense", "They played all day and went home.", "They played all day and go home."),
    ("Tense", "Last night the owl sang in the pine.", "Last night the owl sings in the pine."),
    ("Tense", "The rabbit hopped over the log and hid.", "The rabbit hopped over the log and hide."),
    ("Tense", "She baked a pie and shared it with us.", "She baked a pie and share it with us."),
    ("Tense", "Long ago a king built a stone bridge.", "Long ago a king builds a stone bridge."),
    ("Tense", "He picked up the cup and drank water.", "He picked up the cup and drink water."),
    # 4. Articles (a / an) (10)
    ("Articles", "She ate an apple in the garden.", "She ate a apple in the garden."),
    ("Articles", "He saw a big dog near the pond.", "He saw an big dog near the pond."),
    ("Articles", "An old owl sat in the dark tree.", "A old owl sat in the dark tree."),
    ("Articles", "Lily found a shiny red ball.", "Lily found an shiny red ball."),
    ("Articles", "Ben drew an orange sun on paper.", "Ben drew a orange sun on paper."),
    ("Articles", "There was an empty jar on the shelf.", "There was a empty jar on the shelf."),
    ("Articles", "Max carried a wooden stick home.", "Max carried an wooden stick home."),
    ("Articles", "She heard an echo in the quiet cave.", "She heard a echo in the quiet cave."),
    ("Articles", "A bright star shone over the hill.", "An bright star shone over the hill."),
    ("Articles", "They built an iron gate by the road.", "They built a iron gate by the road."),
    # 5. Story-Logic (10)
    ("Story-Logic", "He was sad because he lost his toy.", "He was happy because he lost his toy."),
    ("Story-Logic", "She smiled because she found her dog.", "She cried because she found her dog."),
    ("Story-Logic", "The sun was bright and the day was warm.", "The sun was bright and the day was dark."),
    ("Story-Logic", "The door was locked so he could not open it.", "The door was locked so he opened it easily."),
    ("Story-Logic", "It was raining so she stayed inside.", "It was raining so the ground was dry."),
    ("Story-Logic", "He was hungry so he ate a big bowl of soup.", "He was hungry so he threw away his food."),
    ("Story-Logic", "The fire was hot so she stepped back.", "The fire was hot so she touched the flame."),
    ("Story-Logic", "Night fell and the sky turned dark.", "Night fell and the sky turned sunny."),
    ("Story-Logic", "The puppy was tired so it fell asleep.", "The puppy was tired so it raced all night."),
    ("Story-Logic", "Winter arrived and cold snow covered the ground.", "Winter arrived and hot sand covered the snow."),
    # 6. Orthography (10)
    ("Orthography", "Once upon a time. The boy smiled.", "Once upon a time. the boy smiled."),
    ("Orthography", "She went home to sleep.", "She went homm to slep."),
    ("Orthography", "The little bird flew away.", "The litle brd flew awy."),
    ("Orthography", "Thank you very much!", "Thnk yoo vry mch!"),
    ("Orthography", "They walked in the sunny park.", "They wlked in teh suny prk."),
    ("Orthography", "The friendly dog wagged its tail.", "The frendly dgo waged its tial."),
    ("Orthography", "Please bring the green blanket.", "Plese brng the gren blnket."),
    ("Orthography", "Morning light filled the small room.", "Mornng lght filed the smal rom."),
    ("Orthography", "Children laughed near the water.", "Chldren lafed neer the wter."),
    ("Orthography", "Good night, little bear.", "Gud nite, litle ber."),
]

MQAR_KEYS: bytes = b"abcdefghijklmno"
MQAR_VALS: bytes = b"0123456789"


# ==============================================================================
# Clean Deterministic Synthetic Corpora (Offline Fallback & Distinct OOD)
# ==============================================================================
def generate_synthetic_stories(target_bytes: int = 2_000_000, seed: int = 42) -> bytes:
    """Generate clean, varied ASCII short stories deterministically for offline runs."""
    rng = random.Random(seed)
    names_f = [
        "Lily", "Mia", "Emma", "Lucy", "Anna", "Nora", "Ruby", "Clara",
        "Sofia", "Grace", "Hazel", "Alice", "Maya", "Ella", "Hannah", "Chloe",
    ]
    names_m = [
        "Tom", "Max", "Ben", "Leo", "Sam", "Jack", "Owen", "Noah",
        "Liam", "Henry", "Miles", "Ethan", "Lucas", "Arthur", "Finn", "Caleb",
    ]
    animals = [
        "little dog", "fluffy cat", "tiny bird", "brown bunny", "small frog",
        "happy duck", "spotted puppy", "clever fox", "gentle deer", "sleepy owl",
        "red squirrel", "curious turtle", "gray mouse", "young pony",
    ]
    places = [
        "in the green park", "near the blue pond", "under a tall oak tree",
        "in the sunny garden", "by the wooden bridge", "along the winding path",
        "beside the quiet meadow", "behind the red barn", "at the edge of the forest",
        "on the mossy hill", "near the stone fountain", "across the soft lawn",
    ]
    objects = [
        "shiny red ball", "wooden key", "yellow kite", "warm blanket",
        "sweet red apple", "painted box", "silver whistle", "striped scarf",
        "brass compass", "paper boat", "blue ribbon", "glass marble",
        "woven basket", "copper bell",
    ]
    openers = [
        "One sunny morning", "On a quiet afternoon", "Once upon a time",
        "One warm spring day", "Early one bright day", "After a gentle rain",
        "Before the afternoon breeze", "On a crisp autumn morning",
    ]
    adjectives = [
        "cheerful", "patient", "curious", "brave", "kind", "quiet", "clever", "careful",
    ]
    snacks = [
        "warm bread", "fresh berries", "honey cakes", "sweet pears", "oat cookies", "apple pie",
    ]

    chunks: list[bytes] = []
    total = 0
    while total < target_bytes:
        is_f = rng.random() < 0.5
        hero = rng.choice(names_f if is_f else names_m)
        subj, obj_p, poss = ("she", "her", "her") if is_f else ("he", "him", "his")
        friend = rng.choice(names_m if is_f else names_f)
        animal = rng.choice(animals)
        place = rng.choice(places)
        item = rng.choice(objects)
        item2 = rng.choice(objects)
        op = rng.choice(openers)
        adj = rng.choice(adjectives)
        snack = rng.choice(snacks)

        mode = rng.randrange(5)
        if mode == 0:
            story = (
                f"{op}, a {adj} child named {hero} walked {place}. "
                f"{hero} discovered a {item} resting in the tall grass. "
                f"Soon, a {animal} came close and sniffed the {item}. "
                f"\"Would you like to play with me?\" asked {hero} with a bright smile. "
                f"They chased each other until evening, and {hero} returned home feeling very happy.\n\n"
            )
        elif mode == 1:
            story = (
                f"{op}, {hero} misplaced {poss} favorite {item} {place}. "
                f"{hero} felt worried because {subj} could not see it anywhere. "
                f"Then {friend} hurried over to help {obj_p} search behind the bushes. "
                f"A friendly {animal} pointed toward the {item} beside a smooth stone. "
                f"\"Thank you so much!\" cried {hero}. {hero} and {friend} laughed and walked back together.\n\n"
            )
        elif mode == 2:
            story = (
                f"{op}, {hero} and {friend} packed {snack} and a {item} for a trip {place}. "
                f"The wind rustled the leaves while a {animal} watched from a low branch. "
                f"{hero} shared a small piece of {snack}, and the {animal} ate it gladly. "
                f"Later they built a tiny shelter from twigs and told stories until sunset.\n\n"
            )
        elif mode == 3:
            story = (
                f"{hero} wanted to make a gift for {friend}, so {subj} painted a {item} with bright colors. "
                f"While the paint dried {place}, a {animal} trotted past carrying a {item2}. "
                f"\"Be careful not to smudge it!\" called {hero} gently. "
                f"When {friend} opened the gift, both children clapped and celebrated with {snack}.\n\n"
            )
        else:
            story = (
                f"{op}, dark clouds drifted over the hills, and drops of rain began to fall {place}. "
                f"{hero} sheltered a shivering {animal} under {poss} coat and held onto a {item}. "
                f"Once the clouds parted, a wide rainbow stretched across the clear sky. "
                f"{hero} waved goodbye to the {animal} and skipped down the dry road toward home.\n\n"
            )
        encoded = story.encode("ascii")
        chunks.append(encoded)
        total += len(encoded)
    return b"".join(chunks)[:target_bytes]


def generate_synthetic_ood_corpus(target_bytes: int = 120_000, seed: int = 1337) -> bytes:
    """Generate a distinct non-story ASCII OOD validation corpus (chronicles, craft logs, verse)."""
    rng = random.Random(seed)
    ports = [
        "Portsmouth", "Valletta", "Bergen", "Cadiz", "Bristol", "Antwerp", "Genoa", "Halifax",
    ]
    vessels = [
        "brigantine", "schooner", "sloop", "corvette", "frigate", "ketch", "barque", "cutter",
    ]
    metals = [
        "annealed copper", "cast bronze", "tempered steel", "sheet tin", "wrought iron", "sterling wire",
    ]
    instruments = [
        "sextant", "chronometer", "barometer", "theodolite", "astrolabe", "caliper", "pendulum",
    ]
    speakers = [
        "CAPTAIN", "STEWARD", "CLERK", "NAVIGATOR", "WATCHMAN", "ARTISAN", "SURVEYOR", "CHRONICLER",
    ]
    winds = [
        "northerly squall", "steady easterly", "slack tide", "heavy swell", "clear calm", "gusting west wind",
    ]
    minerals = [
        "quartz", "basalt", "limestone", "slate", "granite", "feldspar", "sandstone", "mica",
    ]

    chunks: list[bytes] = []
    total = 0
    entry_num = 1
    while total < target_bytes:
        style = rng.randrange(4)
        if style == 0:
            port = rng.choice(ports)
            vessel = rng.choice(vessels)
            wind = rng.choice(winds)
            inst = rng.choice(instruments)
            deg = rng.randint(12, 68)
            knots = rng.randint(3, 14)
            text = (
                f"LOG ENTRY {entry_num:04d} -- Off {port}, bearing {deg} degrees north.\n"
                f"The {vessel} held {knots} knots against a {wind}. "
                f"Readings on the {inst} remained steady through the second watch; "
                f"rigging inspected, ballast dry, lantern oil tallied at forty measures.\n\n"
            )
        elif style == 1:
            sp1 = rng.choice(speakers)
            sp2 = rng.choice([s for s in speakers if s != sp1])
            inst = rng.choice(instruments)
            metal = rng.choice(metals)
            port = rng.choice(ports)
            text = (
                f"{sp1}:\n"
                f"  Hath the ledger arrived from {port}, or lingers it yet upon the quay?\n"
                f"{sp2}:\n"
                f"  It lies sealed within the cedar chest, alongside the {inst} of {metal}.\n"
                f"  Should the council summon us at dawn, every figure shall stand proven.\n\n"
            )
        elif style == 2:
            metal = rng.choice(metals)
            inst = rng.choice(instruments)
            temp = rng.randint(180, 640)
            mm = rng.randint(2, 48)
            text = (
                f"Workshop Note [{entry_num}]: Fabricating a {inst} housing from {metal}.\n"
                f"Tolerance fixed at +/-0.{mm:02d} mm after heating to {temp} K and slow cooling. "
                f"Lubricate the spindle lightly; verify zero backlash before mounting the dial.\n\n"
            )
        else:
            m1, m2 = rng.sample(minerals, 2)
            elev = rng.randint(120, 2400)
            port = rng.choice(ports)
            text = (
                f"Field Survey {entry_num}: Ridge above {port}, elevation {elev} meters.\n"
                f"Exposed strata show dark {m1} veins cutting across weathered {m2} beds. "
                f"Drainage runs southward into narrow gravel channels with sparse alpine moss.\n\n"
            )
        entry_num += 1
        encoded = text.encode("ascii")
        chunks.append(encoded)
        total += len(encoded)
    return b"".join(chunks)[:target_bytes]


def compute_compression_stats(
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    ood_arr: np.ndarray,
) -> dict[str, float]:
    """Compute reference non-neural compression metrics (unigram, bigram, zlib-9 BPB)."""
    sample_tr = train_arr[: min(len(train_arr), 4_000_000)]
    uni = np.bincount(sample_tr, minlength=256).astype(np.float64) + 1.0
    uni /= uni.sum()
    unigram_val_bpb = float(-np.mean(np.log2(uni[val_arr])))

    if len(sample_tr) > 1 and len(val_arr) > 1:
        pair_idx = sample_tr[:-1].astype(np.int64) * 256 + sample_tr[1:].astype(np.int64)
        bi = np.bincount(pair_idx, minlength=65536).astype(np.float64).reshape(256, 256) + 0.5
        bi /= bi.sum(axis=1, keepdims=True)
        bigram_val_bpb = float(-np.mean(np.log2(bi[val_arr[:-1], val_arr[1:]])))
    else:
        bigram_val_bpb = unigram_val_bpb

    val_raw = val_arr.tobytes()
    ood_raw = ood_arr.tobytes()
    zlib_val_bpb = (len(zlib.compress(val_raw, level=9)) * 8.0) / max(1, len(val_raw))
    zlib_ood_bpb = (len(zlib.compress(ood_raw, level=9)) * 8.0) / max(1, len(ood_raw))
    return {
        "uniform_bpb": 8.0,
        "unigram_val_bpb": unigram_val_bpb,
        "bigram_val_bpb": bigram_val_bpb,
        "zlib_val_bpb": zlib_val_bpb,
        "zlib_ood_bpb": zlib_ood_bpb,
    }


@dataclass
class ArenaDatasets:
    """Device-resident byte corpora for zero-copy LM batch sampling."""

    train_bytes: torch.Tensor
    val_bytes: torch.Tensor
    ood_val_bytes: torch.Tensor
    device: torch.device
    source_name: str = "synthetic_stories"
    ood_source_name: str = "synthetic_ood"
    zlib_val_bpb: float = 2.0
    zlib_ood_bpb: float = 2.5
    unigram_val_bpb: float = 4.5
    bigram_val_bpb: float = 3.5
    _default_gen: Optional[torch.Generator] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)
        if self.train_bytes.dtype != torch.uint8:
            self.train_bytes = self.train_bytes.to(dtype=torch.uint8)
        if self.val_bytes.dtype != torch.uint8:
            self.val_bytes = self.val_bytes.to(dtype=torch.uint8)
        if self.ood_val_bytes.dtype != torch.uint8:
            self.ood_val_bytes = self.ood_val_bytes.to(dtype=torch.uint8)
        self.train_bytes = self.train_bytes.to(device=self.device, non_blocking=False).contiguous()
        self.val_bytes = self.val_bytes.to(device=self.device, non_blocking=False).contiguous()
        self.ood_val_bytes = self.ood_val_bytes.to(device=self.device, non_blocking=False).contiguous()

    def get_split(self, split: str) -> torch.Tensor:
        key = split.lower()
        if key == "train":
            return self.train_bytes
        if key in ("val", "validation", "id_val"):
            return self.val_bytes
        if key in ("ood", "ood_val", "ood_validation"):
            return self.ood_val_bytes
        raise ValueError(f"Unknown split {split!r}; expected 'train', 'val', or 'ood_val'.")

    def sample_lm_batch(
        self,
        split: str,
        batch_size: int,
        seq_len: int,
        rng_or_generator: Optional[Union[torch.Generator, random.Random, np.random.Generator]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized on-device gather of (x, y) byte sequences with zero CPU->GPU copies."""
        buf = self.get_split(split)
        max_start = buf.numel() - seq_len - 1
        if max_start <= 0:
            raise ValueError(
                f"Split {split!r} length ({buf.numel()}) must be > seq_len + 1 ({seq_len + 1})."
            )

        if rng_or_generator is None:
            starts = torch.randint(0, max_start, (batch_size,), device=self.device, dtype=torch.long)
        elif isinstance(rng_or_generator, torch.Generator):
            gen_dev = rng_or_generator.device
            if torch.device(gen_dev) == self.device:
                starts = torch.randint(
                    0, max_start, (batch_size,), generator=rng_or_generator, device=self.device, dtype=torch.long
                )
            else:
                starts = torch.randint(
                    0, max_start, (batch_size,), generator=rng_or_generator, device=gen_dev, dtype=torch.long
                ).to(self.device)
        elif isinstance(rng_or_generator, np.random.Generator):
            starts_np = rng_or_generator.integers(0, max_start, size=batch_size, dtype=np.int64)
            starts = torch.from_numpy(starts_np).to(self.device)
        elif isinstance(rng_or_generator, random.Random):
            starts = torch.tensor(
                [rng_or_generator.randrange(max_start) for _ in range(batch_size)],
                device=self.device,
                dtype=torch.long,
            )
        else:
            raise TypeError(f"Unsupported rng_or_generator type: {type(rng_or_generator)!r}")

        offsets = torch.arange(seq_len + 1, device=self.device, dtype=torch.long)
        indices = starts.unsqueeze(1) + offsets.unsqueeze(0)
        chunk = buf[indices].long()
        return chunk[:, :-1], chunk[:, 1:]


def _stream_tinystories_split(split: str, target_bytes: int) -> bytes:
    """Stream ASCII bytes from roneneldan/TinyStories official train/validation split."""
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    buf = bytearray()
    for row in ds:
        txt = row.get("text", "")
        if not txt:
            continue
        txt = txt.strip()
        if not txt:
            continue
        buf.extend(txt.encode("ascii", errors="ignore"))
        buf.extend(b"\n\n")
        if len(buf) >= target_bytes:
            break
    if len(buf) < min(target_bytes, 4096):
        raise RuntimeError(f"TinyStories split={split!r} yielded insufficient bytes ({len(buf)}).")
    return bytes(buf[:target_bytes])


def _fetch_tinyshakespeare(target_bytes: int, timeout: float = 5.0) -> bytes:
    """Fetch TinyShakespeare as an online OOD validation corpus with a short timeout."""
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    req = urllib.request.Request(url, headers={"User-Agent": "genesis-evo/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    clean = raw.decode("utf-8", errors="ignore").encode("ascii", errors="ignore")
    if len(clean) < min(target_bytes, 4096):
        raise RuntimeError("TinyShakespeare response too short.")
    return clean[:target_bytes]


def load_arena_datasets(
    device: Union[torch.device, str],
    max_corpus_bytes: int = 4_000_000,
    val_bytes: int = 100_000,
    offline_fallback: bool = True,
    *,
    force_synthetic: bool = False,
    cache_dir: Optional[str] = None,
    seed: int = 42,
) -> ArenaDatasets:
    """Load TinyStories (train + validation) + OOD corpus directly into device memory.

    Streams `roneneldan/TinyStories` official `train` and `validation` splits when
    online and `datasets` is installed. Falls back cleanly and deterministically to
    synthetic ASCII stories + a distinct non-template OOD corpus when offline.
    """
    dev = torch.device(device)
    train_target = max(int(max_corpus_bytes), 4096)
    val_target = max(int(val_bytes), 2048)

    train_raw: Optional[bytes] = None
    val_raw: Optional[bytes] = None
    ood_raw: Optional[bytes] = None
    source_name = "synthetic_stories"
    ood_source_name = "synthetic_ood"
    online_succeeded = False

    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        tr_cache = os.path.join(cache_dir, f"tinystories_train_{train_target}.bin")
        va_cache = os.path.join(cache_dir, f"tinystories_val_{val_target}.bin")
        ood_cache = os.path.join(cache_dir, f"ood_val_{val_target}.bin")
        if (
            not force_synthetic
            and os.path.exists(tr_cache)
            and os.path.exists(va_cache)
            and os.path.getsize(tr_cache) >= train_target
            and os.path.getsize(va_cache) >= val_target
        ):
            with open(tr_cache, "rb") as f:
                train_raw = f.read(train_target)
            with open(va_cache, "rb") as f:
                val_raw = f.read(val_target)
            source_name = "tinystories"
            online_succeeded = True
            if os.path.exists(ood_cache) and os.path.getsize(ood_cache) >= val_target:
                with open(ood_cache, "rb") as f:
                    ood_raw = f.read(val_target)
                ood_source_name = "tinyshakespeare"

    if train_raw is None and not force_synthetic:
        try:
            train_raw = _stream_tinystories_split("train", train_target)
            val_raw = _stream_tinystories_split("validation", val_target)
            source_name = "tinystories"
            online_succeeded = True
            if cache_dir is not None:
                with open(os.path.join(cache_dir, f"tinystories_train_{train_target}.bin"), "wb") as f:
                    f.write(train_raw)
                with open(os.path.join(cache_dir, f"tinystories_val_{val_target}.bin"), "wb") as f:
                    f.write(val_raw)
        except Exception:
            if not offline_fallback:
                raise
            train_raw = None
            val_raw = None

    if train_raw is None or val_raw is None:
        train_raw = generate_synthetic_stories(target_bytes=train_target, seed=seed)
        val_raw = generate_synthetic_stories(target_bytes=val_target, seed=seed + 10_007)
        source_name = "synthetic_stories"

    if ood_raw is None and online_succeeded and not force_synthetic:
        try:
            ood_raw = _fetch_tinyshakespeare(val_target, timeout=5.0)
            ood_source_name = "tinyshakespeare"
            if cache_dir is not None:
                with open(os.path.join(cache_dir, f"ood_val_{val_target}.bin"), "wb") as f:
                    f.write(ood_raw)
        except Exception:
            ood_raw = None

    if ood_raw is None:
        ood_raw = generate_synthetic_ood_corpus(target_bytes=val_target, seed=seed + 997)
        ood_source_name = "synthetic_ood"

    train_arr = np.frombuffer(train_raw, dtype=np.uint8).copy()
    val_arr = np.frombuffer(val_raw, dtype=np.uint8).copy()
    ood_arr = np.frombuffer(ood_raw, dtype=np.uint8).copy()

    stats = compute_compression_stats(train_arr, val_arr, ood_arr)

    return ArenaDatasets(
        train_bytes=torch.from_numpy(train_arr).to(device=dev, dtype=torch.uint8).contiguous(),
        val_bytes=torch.from_numpy(val_arr).to(device=dev, dtype=torch.uint8).contiguous(),
        ood_val_bytes=torch.from_numpy(ood_arr).to(device=dev, dtype=torch.uint8).contiguous(),
        device=dev,
        source_name=source_name,
        ood_source_name=ood_source_name,
        zlib_val_bpb=stats["zlib_val_bpb"],
        zlib_ood_bpb=stats["zlib_ood_bpb"],
        unigram_val_bpb=stats["unigram_val_bpb"],
        bigram_val_bpb=stats["bigram_val_bpb"],
    )


def sample_lm_batch(
    datasets: ArenaDatasets,
    split: str = "train",
    batch_size: int = 64,
    seq_len: int = 128,
    rng_or_generator: Optional[Union[torch.Generator, random.Random, np.random.Generator]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper delegating to `ArenaDatasets.sample_lm_batch`."""
    return datasets.sample_lm_batch(
        split=split,
        batch_size=batch_size,
        seq_len=seq_len,
        rng_or_generator=rng_or_generator,
    )


def sample_parity_batch(
    batch_size: int,
    seq_len: int,
    device: Union[torch.device, str],
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a running XOR parity batch encoded as ASCII '0' (48) and '1' (49).

    Returns `(x_ascii, y_ascii)` of shape `[batch_size, seq_len]` where
    `y_ascii[:, t]` is the cumulative XOR parity of `x_ascii[:, :t+1]`.
    """
    dev = torch.device(device)
    if generator is not None and torch.device(generator.device) == dev:
        bits = torch.randint(0, 2, (batch_size, seq_len), device=dev, generator=generator, dtype=torch.long)
    elif generator is not None:
        bits = torch.randint(
            0, 2, (batch_size, seq_len), device=generator.device, generator=generator, dtype=torch.long
        ).to(dev)
    else:
        bits = torch.randint(0, 2, (batch_size, seq_len), device=dev, dtype=torch.long)

    parity = torch.cumsum(bits, dim=1) % 2
    zero_byte = ord("0")
    return bits + zero_byte, parity + zero_byte


def sample_mqar_batch(
    batch_size: int,
    num_pairs: int = 6,
    distractor_len: int = 16,
    device: Union[torch.device, str] = "cpu",
    *,
    num_queries: int = 3,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized Multi-Query Associative Recall (MQAR) batch over ASCII bytes.

    Sequence format:
        `k1=v1;k2=v2;...kP=vP;....(distractor_len)....?kq1=vq1?kq2=vq2...`

    Returns:
        seq: `[B, L]` int64 ASCII byte sequence.
        query_pos: `[B, Q]` int64 positions of '=' right before each queried value
            (directly indexing `logits = model(seq[:, :-1])[0]`).
        targets: `[B, Q]` int64 ASCII value bytes expected at `query_pos`.
    """
    dev = torch.device(device)
    n_keys = len(MQAR_KEYS)
    n_vals = len(MQAR_VALS)
    if num_pairs > n_keys:
        raise ValueError(f"num_pairs ({num_pairs}) cannot exceed available keys ({n_keys}).")
    q_count = max(1, min(num_queries, num_pairs))

    keys_t = torch.tensor(list(MQAR_KEYS), device=dev, dtype=torch.long)
    vals_t = torch.tensor(list(MQAR_VALS), device=dev, dtype=torch.long)

    def _rand(shape: tuple[int, ...]) -> torch.Tensor:
        if generator is not None and torch.device(generator.device) == dev:
            return torch.rand(shape, device=dev, generator=generator)
        if generator is not None:
            return torch.rand(shape, device=generator.device, generator=generator).to(dev)
        return torch.rand(shape, device=dev)

    def _randint(high: int, shape: tuple[int, ...]) -> torch.Tensor:
        if generator is not None and torch.device(generator.device) == dev:
            return torch.randint(0, high, shape, device=dev, generator=generator, dtype=torch.long)
        if generator is not None:
            return torch.randint(
                0, high, shape, device=generator.device, generator=generator, dtype=torch.long
            ).to(dev)
        return torch.randint(0, high, shape, device=dev, dtype=torch.long)

    key_perm = _rand((batch_size, n_keys)).argsort(dim=1)[:, :num_pairs]
    chosen_keys = keys_t[key_perm]  # [B, P]
    chosen_vals = vals_t[_randint(n_vals, (batch_size, num_pairs))]  # [B, P]

    eq_tok = torch.full((batch_size, num_pairs), ord("="), device=dev, dtype=torch.long)
    semi_tok = torch.full((batch_size, num_pairs), ord(";"), device=dev, dtype=torch.long)
    kv_seg = torch.stack([chosen_keys, eq_tok, chosen_vals, semi_tok], dim=-1).reshape(
        batch_size, 4 * num_pairs
    )

    dist_seg = torch.full((batch_size, distractor_len), ord("."), device=dev, dtype=torch.long)

    q_perm = _rand((batch_size, num_pairs)).argsort(dim=1)[:, :q_count]
    q_keys = torch.gather(chosen_keys, 1, q_perm)
    q_vals = torch.gather(chosen_vals, 1, q_perm)

    qmark_tok = torch.full((batch_size, q_count), ord("?"), device=dev, dtype=torch.long)
    qeq_tok = torch.full((batch_size, q_count), ord("="), device=dev, dtype=torch.long)
    query_seg = torch.stack([qmark_tok, q_keys, qeq_tok, q_vals], dim=-1).reshape(
        batch_size, 4 * q_count
    )

    seq = torch.cat([kv_seg, dist_seg, query_seg], dim=1)
    base = 4 * num_pairs + distractor_len
    pos_1d = torch.arange(q_count, device=dev, dtype=torch.long) * 4 + (base + 2)
    query_pos = pos_1d.unsqueeze(0).expand(batch_size, q_count).contiguous()
    return seq, query_pos, q_vals


__all__ = [
    "BLIMP_LITE_PAIRS",
    "MQAR_KEYS",
    "MQAR_VALS",
    "ArenaDatasets",
    "compute_compression_stats",
    "generate_synthetic_ood_corpus",
    "generate_synthetic_stories",
    "load_arena_datasets",
    "sample_lm_batch",
    "sample_mqar_batch",
    "sample_parity_batch",
]
