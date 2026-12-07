"""Local product-image pipeline. The notebook embeds these sections verbatim.

No generative VLM, no image/model retry loop. Raw model scores are retained.
PP-OCR DB/CTC geometry follows PaddleOCR's published preprocessing contract
(Apache-2.0). Community Forensics preprocessing follows the authors' MIT code.
"""

# %% Imports and configuration
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import threading
import time
import unicodedata
import uuid
import warnings
import zipfile
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps
from requests.adapters import HTTPAdapter


MODEL_SPECS = {
    'ocr_det': ('PaddlePaddle/PP-OCRv6_small_det_onnx', '28fe5895c24fd108c19eb3e8479f4ab385fbfc62'),
    'ocr_rec': ('PaddlePaddle/PP-OCRv6_small_rec_onnx', 'b8f84f0b80c529de40b4fbb3544b84fa7233a513'),
    'style': ('google/siglip2-base-patch16-224', '75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'),
    'ai': ('OwensLab/commfor-model-224', '26afc31e6b40c312c3fd42c05a758be62446215b'),
    'ner': ('dslim/bert-base-NER', 'd1a3e8f13f8c3566299d95fcfc9a8d2382a9affc'),
    'name_verify': ('urchade/gliner_small-v2.1', '4e091416cf7c3481db542c2a3d26156916f3a47f'),
    'name_backbone': ('microsoft/deberta-v3-small', 'a36c739020e01763fe789b4b85e2df55d6180012'),
    'face': ('opencv/opencv_zoo', 'd4938dfc9d4ec5d098bfa33e98b3f3345a236586'),
}

# The official PyPI wheel contains the small ONNX weights and upstream license.
# Pin both archive and extracted model; never install/execute code from the wheel.
BODY_ASSET = {
    'name': 'NudeNet-320n-3.4.2',
    'url': 'https://files.pythonhosted.org/packages/1c/ee/1aa02d44ba958cc77e16ff1e41a0aac5e721037db7bf62b9c9d124917f87/nudenet-3.4.2-py3-none-any.whl',
    'archive_sha256': '5937dbd84e5d8e5de038f08ffea5a1bb50a08475776bf2b4795914ce0eaf0331',
    'model_sha256': 'c15d8273adad2d0a92f014cc69ab2d6c311a06777a55545f2c4eb46f51911f0f',
    'license_sha256': '8486a10c4393cee1c25392769ddd3b2d6c242d6ec7928e1414efff7dfb2f07ef',
}


PUBLIC_PRODUCT_COLUMNS = [
    'text_detected', 'detected_text', 'personal_name_detected', 'detected_names',
    'eligible_names', 'human_face_detected', 'signature_detected',
    'ai_face_detected', 'religious_art_detected', 'predicted_label', 'note',
]


@dataclass
class Config:
    input_dir: str = '/kaggle/input/datasets/nguyenduchuy05/data-sell'
    csv_name: str | None = None
    output_root: str = '/kaggle/working/personalization_multimodel'
    mode: str = 'full'  # Always benchmarks first; benchmark mode stops after the sample.
    benchmark_products: int = 128
    target_source_row_ids: list | None = None
    max_products: int | None = None
    gold_labels_csv: str | None = None  # source_row_id,predicted_label or label; manual gold only
    restore_shared_cache: str | None = None  # Optional old output's shared/ directory
    require_gpu: bool = True
    max_gpus: int = 2
    batch_size: int = 4
    vision_batch_size: int = 16
    ner_batch_size: int = 32
    download_workers: int = 6
    prefetch_images: int = 16
    connect_timeout: float = 3
    read_timeout: float = 4
    download_deadline: float = 12
    max_download_mb: int = 25
    max_source_pixels: int = 120_000_000
    prepared_max_side: int = 1600
    keep_prepared_images: bool = False
    ocr_det_side: int = 960
    ocr_max_boxes: int = 40
    ocr_rec_batch: int = 16
    ocr_min_score: float = .65
    ocr_text_chars: int = 100
    ocr_recovery_passes: int = 2
    face_detect_side: int = 1280
    face_min_score: float = .85
    max_face_crops: int = 8
    min_face_pixels: int = 14
    min_auth_crop_side: int = 48
    ort_threads_per_worker: int = 1
    ner_min_score: float = .85
    name_context_margin: float = .015
    name_min_box_area: float = .002
    ner_context_min_score: float = .90
    name_verify_min_score: float = .45
    photo_context_margin: float = .015
    ai_max_for_real: float = .20
    ai_min_for_fake: float = .80
    body_enabled: bool = True
    body_min_score: float = .60
    body_min_area: float = .015
    body_context_margin: float = .015
    body_gate_margin: float = -.025
    body_max_crops: int = 4
    checkpoint_images: int = 100
    checkpoint_seconds: int = 60
    run_budget_minutes: float | None = 90
    max_estimated_full_minutes: float | None = 90
    stop_on_regression_failure: bool = True
    max_model_error_rate: float = .10
    create_zip: bool = True
    draw_annotations: bool = True
    version: str = 'multimodel-1.3.0'

    def validate(self):
        if self.mode not in {'benchmark', 'full'}:
            raise ValueError('mode phải là benchmark hoặc full')
        if not 0 <= self.ai_max_for_real < self.ai_min_for_fake <= 1:
            raise ValueError('Kiểm tra ngưỡng real/AI')
        for key in ['batch_size', 'vision_batch_size', 'ner_batch_size', 'benchmark_products',
                    'download_workers', 'prefetch_images', 'ocr_max_boxes', 'max_face_crops']:
            if getattr(self, key) < 1:
                raise ValueError(f'{key} phải >=1')
        for key in ['run_budget_minutes', 'max_estimated_full_minutes']:
            value = getattr(self, key)
            if value is not None and value <= 0:
                raise ValueError(f'{key} phải >0 hoặc None')
        if not 0 <= self.ocr_recovery_passes <= 2:
            raise ValueError('ocr_recovery_passes phải từ 0 đến 2')
        if (not 0 <= self.name_min_box_area <= 1 or not 0 <= self.ner_context_min_score <= 1
                or not 0 <= self.name_verify_min_score <= 1):
            raise ValueError('Kiểm tra ngưỡng tên/diện tích chữ')
        if self.target_source_row_ids is not None:
            self.target_source_row_ids = sorted(parse_row_ids(self.target_source_row_ids))
        if (not isinstance(self.body_enabled, bool) or not 0 <= self.body_min_score <= 1
                or not 0 <= self.body_min_area <= 1 or not 0 <= self.body_context_margin <= 1
                or not -1 <= self.body_gate_margin <= self.body_context_margin
                or not isinstance(self.body_max_crops, int) or not 1 <= self.body_max_crops <= 8):
            raise ValueError('Kiểm tra cấu hình nhánh cơ thể')
        return self


# %% Prompt banks: classification descriptions, not generative instructions
STYLE_PROMPTS = {
    'private_photo': [
        'a real camera snapshot of ordinary people, a family or a couple',
        'a natural personal selfie or a family photo collage printed as a gift',
        'a real baby photograph or a private wedding photograph',
        'an ordinary family vacation photograph, a personal photo with people and their pets',
        'a restored old family photograph of parents with their child',
        'small personal photographs arranged in a photo collage gift with floral frames',
    ],
    'photo_composite': [
        'a personalized photo montage with an ordinary person face placed on a racing driver body',
        'a custom gift portrait made from a child or family photograph with racing cars and sponsor logos',
        'a personal photo cutout composited into a dramatic background or a fictional costume',
    ],
    'fine_art': [
        'a decorative watercolor or oil painting, an art print with an artist signature',
        'a classical painted portrait or a decorative human illustration',
        'a digitally painted family portrait with visible brush strokes and painterly faces',
        'an oil painting of a mother and child, a couple, or people with a horse or car',
        'a digitally painted wedding portrait of a bride and groom with visible painterly brushwork',
    ],
    'religious_art': [
        'religious artwork depicting Jesus Christ, a saint or a deity',
        'a painted religious icon or a statue of a religious figure',
        'a Christmas religious hymn or Bible verse in calligraphy about Christ or Jesus',
        'a Catholic devotional illustration with a Virgin Mary emblem and religious lettering',
    ],
    'character_art': [
        'a cartoon, anime, comic or fictional character illustration',
        'a decorative Santa Claus, Christmas character, doll or nutcracker',
        'a three dimensional rendered character, fantasy person or AI illustration',
        'a stock Christmas scene of Santa Claus with a white beard and red hat sitting with pets',
    ],
    'public_poster': [
        'a stock celebrity poster, movie character poster or commercial sports fan art',
        'an advertisement or public campaign poster with printed public names',
        'an archival black and white photograph of a famous rock band performing a concert',
        'a stock music poster featuring a famous singer, band or celebrity for fan merchandise',
        'a theatrical movie poster with actors, a film title and credits',
        'a licensed cartoon character poster listing the names of famous fictional characters',
        'a professional sports photograph of basketball or football players during a game',
        'fan merchandise showing the public names and jersey numbers of famous athletes',
        'a book cover showing the public author name and the title of a novel',
        'a military unit badge or commemorative war emblem with printed place names',
    ],
    'sticker_pattern': [
        'a decorative phone case covered in many small pop music stickers, icons, lyrics and references',
        'an all over stock sticker pattern with tiny labels and public place names',
    ],
    'brand_logo': [
        'a company logo, sponsor logos, brand lettering or a business advertisement',
        'commercial sports merchandise with team and sponsor brand logos',
        'football fan merchandise with a club name, club slogan and sponsor names',
    ],
    'name_design': [
        'a personalized gift design with an individual recipient name in decorative lettering',
        'a floral monogram with a personal name, a named baby gift or wedding keepsake',
        'an engraved recipient name on jewelry or a custom name printed on a product',
        'a custom drawn sports portrait with the individual person name as personalized text',
        'a printed name label or recipient name added below a picture or a quote',
    ],
    'monogram_design': [
        'a personalized monogram print with one large initial and a first name written across it',
        'a floral initial with an individual girl name in elegant cursive lettering',
    ],
    'pet_name_design': [
        'a custom pet portrait gift with the pet name written below the animal picture',
        'a pet memorial portrait with a personal name and dates',
        'a collage of personal pet photographs with the pet name as a caption',
    ],
    'generic_text': [
        'a generic greeting, holiday slogan, quote or ordinary printed message',
        'a decorative text design saying Merry Christmas, Happy Birthday, Mom or Dad',
        'a motivational quote with ordinary words in decorative cursive typography',
        'a botanical herb identification print with plant names, Latin scientific names and descriptions',
        'a poem or a page of printed prose with decorative illustrations',
    ],
    'artist_credit': [
        'an art print signed with the artist name in a small corner of the picture',
        'a painting with an artist signature or artist credit rather than a recipient name',
    ],
    'synthetic_portrait': [
        'an AI generated photorealistic studio portrait of a model with flawless artificial skin',
        'a synthetic glamour model portrait with idealized features and unnaturally smooth skin',
    ],
    'animal': [
        'a photograph or portrait of a dog, cat or another animal, without a human face',
        'a collage of pet dog photographs',
    ],
    'other': ['a product pattern, abstract design or object without a person or recipient name'],
}
FACE_PROMPTS = {
    'human_photo': [
        'a close up camera photograph of a real human face with natural photographic detail',
        'a real human face cropped from an ordinary family photograph',
    ],
    'illustration': [
        'a drawn or painted face, anime face or cartoon human face',
        'a three dimensional rendered face, doll face, decorative Santa face or sculpture',
        'a realistic human face painted in oils, with visible brush strokes and painted skin',
        'a digitally painted portrait face with smooth artificial painterly skin and stylized eyes',
    ],
    'animal': ['a dog face', 'a cat face or another animal face'],
    'other': ['a pattern or object that is not a visible human face'],
}
# Separate bank: adding body descriptions does not change the old name/face scores.
BODY_PROMPTS = {
    'printed_body': [
        'a novelty apron printed with a photographic hairy male chest and belly',
        'a product design depicting a realistic bare human torso printed on fabric',
        'a photorealistic human body image printed on a gift, blanket, mug or phone case',
    ],
    'body_photo': [
        'an isolated camera photograph of a bare human chest and abdomen without a face',
        'a close up photographic human torso with natural skin detail',
    ],
    'wearer': [
        'a product photograph of a real person wearing a shirt or apron, skin outside the garment',
        'a fashion model wearing swimwear or underwear in a clothing advertisement',
        'a person holding a product, with real hands or skin outside the printed design',
    ],
    'art_body': [
        'a painted or cartoon human body, anime character, sculpture or mannequin',
        'a classical religious painting or statue depicting a human body',
    ],
    'other': [
        'an animal, fur, leather, wood, abstract pattern or object without a photographic human torso',
        'a decorated product without a human body printed on its surface',
    ],
}
BODY_LABELS = ['FEMALE_GENITALIA_COVERED', 'FACE_FEMALE', 'BUTTOCKS_EXPOSED',
    'FEMALE_BREAST_EXPOSED', 'FEMALE_GENITALIA_EXPOSED', 'MALE_BREAST_EXPOSED',
    'ANUS_EXPOSED', 'FEET_EXPOSED', 'BELLY_COVERED', 'FEET_COVERED', 'ARMPITS_COVERED',
    'ARMPITS_EXPOSED', 'FACE_MALE', 'BELLY_EXPOSED', 'MALE_GENITALIA_EXPOSED',
    'ANUS_COVERED', 'FEMALE_BREAST_COVERED', 'BUTTOCKS_COVERED']
BODY_TARGET_CLASSES = {'BUTTOCKS_EXPOSED', 'FEMALE_BREAST_EXPOSED', 'FEMALE_GENITALIA_EXPOSED',
    'MALE_BREAST_EXPOSED', 'ANUS_EXPOSED', 'BELLY_EXPOSED', 'MALE_GENITALIA_EXPOSED'}
NAME_ENTITY_TYPES = ['person', 'pet name', 'organization', 'location', 'plant']
FACE_EXCLUDED_CONTEXTS = ['religious_art', 'character_art', 'fine_art', 'public_poster', 'synthetic_portrait']
GENERIC_NAME_WORDS = set('''mom mommy mum mummy dad daddy grandma grandpa grandmother grandfather
    nana papa family love forever merry christmas happy birthday anniversary relax bestie coach
    sister brother wife husband daughter son grandson granddaughter angel angels baby girl boy
    new home first year est established rn director mother father aunt uncle thank you and the
    our your my to from of in with for by made handmade gift custom personalized name text
    logo company official sponsor owner ceo design designs art artist copyright all rights reserved'''.split())
GENERIC_NAME_WORDS.update('''ma pa coach teacher team school club collection electric guitar retro
    mahjong calendar advent acrylic ornament ornaments vintage classic edition limited music album
    concert tour road street avenue city park games sports racing driver world technologies motorsport
    monster petronas santander oracle bybit honda pirelli mobil shell dell season player
    pink door bakehouse bakery cafe playhouse kind smart brave strong handsome beautiful capable grateful
    enough loved fearless athlete refused anything best they can be is where us me i am
    small big little day night today tomorrow yesterday always dream dreams'''.split())
# Ordinary typography is not evidence of a person's name. These are general
# product/grammar terms, not product IDs, providers, or benchmark answers.
GENERIC_NAME_WORDS.update('''focus walk falling front back support premium quality comfort sizing
    unisex perfect adventures outdoor business study botanical culinary herb herbs aromatic
    flavorful fresh vegetation foliage leafy brilliant content chocolate bow disco heat
    divine born christ jesus santa disney champions legends football rugby basketball
    never alone together every everything everytime what whats who why when how here
    there have has had this that these those it its just so not we are was were will
    would should could do does did be being been at on up down out into over under
    than then but or if as like all no yes good great fun friends friend loyal'''.split())
KNOWN_DATASET_SHA = 'ed7cd68fa5d85a34c23b5874955dd1b450d0e947211f7532c4d7d9c75edf9a02'
REGRESSION_FIXED_IDS = {311, 346, 3976, 3993, 4092, 799, 1277, 1414}


# %% Serialization, data cleaning and row selection
def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json_text(value), encoding='utf-8')
    os.replace(temporary, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def atomic_csv(frame, path):
    temporary = Path(path).with_suffix('.csv.tmp')
    frame.to_csv(temporary, index=False, encoding='utf-8-sig')
    os.replace(temporary, path)


def parse_row_ids(values):
    values = [str(v).strip() for v in values]
    if any(re.fullmatch(r'[1-9]\d*', v) is None for v in values):
        raise ValueError('source_row_id phải là số nguyên dương')
    return {int(v) for v in values}


def find_source_csv(input_dir, csv_name=None, search_root='/kaggle/input'):
    directory = Path(input_dir)
    if directory.exists() and csv_name:
        chosen = directory / csv_name
        if not chosen.is_file():
            raise FileNotFoundError(str(chosen))
        return chosen
    search = directory if directory.exists() else Path(search_root)
    candidates = sorted(search.rglob(csv_name or '*.csv'))
    suitable = []
    for path in candidates:
        try:
            columns = {str(c).strip().lower() for c in pd.read_csv(path, nrows=0, encoding='utf-8-sig').columns}
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if (('designs' in columns or 'thumbnail' in columns)
                and 'source_row_id' not in columns and 'predicted_label' not in columns):
            suitable.append(path)
    if len(suitable) != 1:
        raise ValueError(f'Tìm thấy {len(suitable)} CSV nguồn. Điền input_dir/csv_name.\n' + '\n'.join(map(str, candidates[:20])))
    return suitable[0]


def split_urls(value):
    good, bad = [], []
    for raw in str(value).split('|'):
        raw = raw.strip()
        if raw.lower() in {'', 'nan', 'none', 'null', 'n/a', 'undefined'}:
            continue
        url = re.sub(r'^(https?):/(?!/)', r'\1://', raw, flags=re.I).replace(' ', '%20')
        try:
            parsed = urlsplit(url)
            valid = parsed.scheme.lower() in {'http', 'https'} and bool(parsed.hostname)
        except ValueError:
            valid = False
        target = good if valid else bad
        if url not in target:
            target.append(url)
    return good, bad


def clean_products(frame):
    df = frame.copy().fillna('')
    df.columns = [str(c).lstrip('\ufeff').strip().lower() for c in df.columns]
    if df.columns.duplicated().any() or 'source_row_id' in df:
        raise ValueError('CSV phải là dữ liệu nguồn, tên cột không trùng')
    if 'designs' not in df and 'thumbnail' not in df:
        raise ValueError('Thiếu designs/thumbnail')
    source_columns = df.columns.tolist()
    source_labels = {key: str(label).lstrip('\ufeff') for key, label in zip(source_columns, frame.columns)}
    overlap = set(source_columns) & set(PUBLIC_PRODUCT_COLUMNS)
    if overlap:
        raise ValueError('Cột đầu vào trùng tên cột kết quả; đổi tên cột gốc trước khi chạy: '
                         + ', '.join(sorted(overlap)))
    for c in df:
        df[c] = df[c].astype(str).str.strip()
    for c in ['provider', 'title', 'product_type', 'size', 'designs', 'thumbnail']:
        if c not in df:
            df[c] = ''
    extras = [c for c in df if re.fullmatch(r'(?:unnamed:\s*\d+)?', c)]
    notes, url_lists, invalids = [], [], []
    repaired, recovered = 0, 0
    for index, row in df.iterrows():
        designs, note = row['designs'], []
        for column in extras:
            fragment = row[column]
            if not fragment:
                continue
            try:
                host = urlsplit(designs).hostname or ''
            except ValueError:
                host = ''
            if '|' not in designs and host.endswith('teepublic.com') and re.fullmatch(r's_\d+\.jpg', fragment):
                designs += ',' + fragment
                repaired += 1
                note.append('Ghép phần URL TeePublic bị tách cột')
            for url in re.findall(r'https?://[^\s;|]+', fragment):
                if url not in designs.split('|'):
                    designs = '|'.join(v for v in [designs, url] if v)
                    recovered += 1
                    note.append('Thu hồi URL đầy đủ từ cột dư')
        df.at[index, 'designs'] = designs
        design_urls, bad_designs = split_urls(designs)
        thumbs, bad_thumbs = split_urls(row['thumbnail'])
        # Thumbnail is used only if designs is absent, never as a retry after failure.
        has_designs = designs.strip().lower() not in {'', 'nan', 'none', 'null', 'n/a', 'undefined'}
        chosen = design_urls if has_designs else thumbs
        source = 'designs' if has_designs else 'thumbnail'
        if not chosen:
            note.append('Không có URL ảnh hợp lệ')
        if not has_designs and thumbs:
            note.append('Thiếu designs, dùng thumbnail làm ảnh đầu vào')
        url_lists.append([(source, url) for url in chosen])
        invalids.append(list(dict.fromkeys(bad_designs + bad_thumbs)))
        notes.append(' | '.join(dict.fromkeys(note)))
    df.insert(0, 'source_row_id', range(1, len(df) + 1))
    df['_images'] = url_lists
    df['invalid_image_urls'] = [json_text(v) for v in invalids]
    df['cleaning_note'] = notes
    df.attrs['source_columns'] = source_columns
    df.attrs['source_column_labels'] = source_labels
    return df, {
        'rows': len(df), 'unique_urls': len({url for pairs in url_lists for _, url in pairs}),
        'rows_without_images': sum(not x for x in url_lists),
        'teepublic_repaired': repaired, 'full_urls_recovered': recovered,
        'duplicate_product_rows_kept': int(frame.duplicated().sum()),
    }


def choose_products(products, cfg):
    selected = products
    if cfg.target_source_row_ids is not None:
        unknown = set(cfg.target_source_row_ids) - set(products.source_row_id)
        if unknown:
            raise ValueError(f'source_row_id không tồn tại: {sorted(unknown)[:20]}')
        selected = selected[selected.source_row_id.isin(cfg.target_source_row_ids)]
    if cfg.max_products is not None:
        selected = selected.head(cfg.max_products)
    if selected.empty:
        raise ValueError('Phạm vi sản phẩm rỗng')
    return selected


# %% Run folders, pinned model assets and cache signatures
class RunContext:
    def __init__(self, cfg, dataset_sha, prompts=None):
        self.cfg = cfg.validate()
        self.root = Path(cfg.output_root)
        feature_spec = {
            'version': cfg.version, 'models': MODEL_SPECS,
            'style_prompts': STYLE_PROMPTS, 'face_prompts': FACE_PROMPTS,
            'name_entity_types': NAME_ENTITY_TYPES,
            'body_asset': BODY_ASSET, 'body_prompts': BODY_PROMPTS,
            'body_enabled': cfg.body_enabled, 'body_max_crops': cfg.body_max_crops,
            'body_gate_margin': cfg.body_gate_margin,
            **{k: getattr(cfg, k) for k in ['prepared_max_side', 'ocr_det_side', 'ocr_max_boxes',
                 'ocr_min_score', 'face_detect_side', 'face_min_score', 'max_face_crops', 'min_face_pixels',
                 'min_auth_crop_side', 'require_gpu', 'ocr_recovery_passes', 'ner_context_min_score']},
        }
        self.feature_signature = stable_hash(feature_spec)
        policy_spec = {k: getattr(cfg, k) for k in ['ner_min_score', 'name_context_margin',
            'photo_context_margin', 'ai_max_for_real', 'ai_min_for_fake', 'ocr_text_chars', 'name_min_box_area', 'name_verify_min_score',
            'body_min_score', 'body_min_area', 'body_context_margin']}
        self.policy_signature = stable_hash({'policy': 'name-face-or-body-review-v4', **policy_spec})
        self.dataset_sha = dataset_sha
        self.run_dir = self.root / f'run_{dataset_sha[:10]}_{self.feature_signature[:8]}_{self.policy_signature[:6]}'
        self.url_dir = self.root / 'shared' / 'urls'
        self.prepared_dir = self.root / 'shared' / 'prepared'
        self.feature_dir = self.root / 'shared' / 'features' / self.feature_signature[:12]
        self.box_dir = self.root / 'shared' / 'boxes' / self.feature_signature[:12]
        self.assets_dir = self.root / 'model_cache'
        for directory in [self.run_dir, self.url_dir, self.prepared_dir, self.feature_dir,
                          self.box_dir, self.assets_dir, self.run_dir / 'annotated_images',
                          self.run_dir / 'image_results']:
            directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.started = time.monotonic()
        self.progress = {}
        if cfg.restore_shared_cache:
            previous_shared = Path(cfg.restore_shared_cache)
            if previous_shared.name != 'shared' or not (previous_shared / 'urls').is_dir():
                raise ValueError('restore_shared_cache phải trỏ đến thư mục shared/ của output cũ')
            if previous_shared.resolve() != (self.root / 'shared').resolve():
                shutil.copytree(previous_shared, self.root / 'shared', dirs_exist_ok=True)
        atomic_json(self.run_dir / 'run_config.json', {
            **asdict(cfg), 'dataset_sha256': dataset_sha, 'feature_signature': self.feature_signature,
            'policy_signature': self.policy_signature, 'feature_spec': feature_spec,
            'policy_spec': policy_spec, 'model_assets_setup_excluded_from_ETA': True,
            'product_export_schema': 'input-plus-11-v1',
            'product_prediction_columns': PUBLIC_PRODUCT_COLUMNS,
        })

    def log(self, message, **state):
        stamp = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds')
        line = f'[{stamp}] {message}'
        with self.lock:
            try:
                print(line, flush=True)
            except UnicodeEncodeError:
                print(line.encode('ascii', errors='backslashreplace').decode('ascii'), flush=True)
            with (self.run_dir / 'progress.log').open('a', encoding='utf-8') as file:
                file.write(line + '\n')
            if state:
                self.progress.update(state)
                self.progress['updated_at'] = stamp
                atomic_json(self.run_dir / 'progress.json', self.progress)

    def feature_path(self, key):
        return self.feature_dir / f'{key}.json'

    def cached_feature(self, key):
        result = read_json(self.feature_path(key))
        return result if result and result.get('feature_signature') == self.feature_signature else None

    def expired(self):
        return self.cfg.run_budget_minutes is not None and time.monotonic() - self.started >= self.cfg.run_budget_minutes * 60


def prepare_assets(ctx):
    from huggingface_hub import hf_hub_download
    assets = {}
    for task, filenames in {
        'ocr_det': ['inference.onnx', 'inference.yml'],
        'ocr_rec': ['inference.onnx', 'inference.yml'],
        'ai': ['model.safetensors', 'config.json'],
        'face': ['models/face_detection_yunet/face_detection_yunet_2023mar.onnx',
                 'models/face_detection_yunet/LICENSE'],
        'name_verify': ['gliner_config.json', 'pytorch_model.bin'],
        'name_backbone': ['config.json', 'tokenizer_config.json', 'spm.model'],
    }.items():
        repo, revision = MODEL_SPECS[task]
        ctx.log(f'[MODEL_ASSET] task={task} repo={repo}')
        assets[task] = {name: hf_hub_download(repo, name, revision=revision, cache_dir=ctx.assets_dir)
                        for name in filenames}
    if ctx.cfg.body_enabled:
        assets['body'] = prepare_body_asset(ctx)
    return assets


def prepare_body_asset(ctx):
    folder = ctx.assets_dir / BODY_ASSET['name']
    folder.mkdir(parents=True, exist_ok=True)
    model, license_file = folder / '320n.onnx', folder / 'LICENSE'
    def valid(path, digest):
        return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest
    if not (valid(model, BODY_ASSET['model_sha256']) and valid(license_file, BODY_ASSET['license_sha256'])):
        ctx.log('[MODEL_ASSET] task=body source=PyPI/nudenet-3.4.2; verify SHA256; license=AGPL-3.0')
        data = io.BytesIO()
        with requests.get(BODY_ASSET['url'], stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(64 * 1024):
                data.write(chunk)
                if data.tell() > 16 * 1024 * 1024:
                    raise RuntimeError('NudeNet archive exceeds pinned asset size limit')
        if hashlib.sha256(data.getvalue()).hexdigest() != BODY_ASSET['archive_sha256']:
            raise RuntimeError('NudeNet archive SHA256 mismatch; refusing unverified model')
        with zipfile.ZipFile(data) as archive:
            for name, destination, digest in [
                ('nudenet/320n.onnx', model, BODY_ASSET['model_sha256']),
                ('nudenet-3.4.2.dist-info/LICENSE', license_file, BODY_ASSET['license_sha256']),
            ]:
                payload = archive.read(name)
                if hashlib.sha256(payload).hexdigest() != digest:
                    raise RuntimeError('NudeNet extracted asset SHA256 mismatch')
                temporary = destination.with_name(destination.name + '.' + uuid.uuid4().hex + '.tmp')
                temporary.write_bytes(payload)
                os.replace(temporary, destination)
    return {'model': str(model), 'license': str(license_file)}


# %% Single-attempt download/decode. Error cache survives policy/model changes.
class ImageStore:
    def __init__(self, ctx):
        self.ctx, self.cfg = ctx, ctx.cfg
        self.local = threading.local()

    def session(self):
        if not hasattr(self.local, 'session'):
            session = requests.Session()
            session.mount('https://', HTTPAdapter(max_retries=0))
            session.mount('http://', HTTPAdapter(max_retries=0))
            session.max_redirects = 2
            session.headers['User-Agent'] = 'Local-Product-Vision/1.0'
            self.local.session = session
        return self.local.session

    def url_path(self, url):
        return self.ctx.url_dir / (hashlib.sha256(url.encode()).hexdigest() + '.json')

    def prepare(self, url, force_image=False):
        started = time.monotonic()
        cached = read_json(self.url_path(url))
        if cached and cached.get('image_url') == url:
            if cached.get('status') == 'download_error':
                return {**cached, 'source': 'cached_error'}
            key = cached.get('content_key')
            if key and not force_image and self.ctx.cached_feature(key):
                return {**cached, 'source': 'feature_cache'}
            if key and cached.get('prepare_spec') == self.cfg.prepared_max_side:
                path = self.ctx.prepared_dir / f'{key}.png'
                if path.is_file():
                    return {**cached, 'prepared_path': str(path), 'source': 'prepared_cache'}
        try:
            payload = io.BytesIO()
            with self.session().get(url, stream=True,
                    timeout=(self.cfg.connect_timeout, self.cfg.read_timeout)) as response:
                response.raise_for_status()
                for chunk in response.iter_content(64 * 1024):
                    if time.monotonic() - started > self.cfg.download_deadline:
                        raise TimeoutError('Quá thời gian tải ảnh')
                    if chunk:
                        payload.write(chunk)
                    if payload.tell() > self.cfg.max_download_mb * 1024 * 1024:
                        raise ValueError('Ảnh vượt giới hạn MB')
            payload.seek(0)
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(payload) as source:
                    width, height = source.size
                    if width * height > self.cfg.max_source_pixels:
                        raise ValueError('Ảnh vượt giới hạn pixel nguồn')
                    if min(width, height) < 8:
                        raise ValueError('Ảnh quá nhỏ để đọc')
                    # The API context can serialize large decodes while small
                    # images keep downloading/decoding concurrently. Notebook
                    # contexts without this hook preserve the original behavior.
                    from contextlib import nullcontext
                    decode_guard = getattr(self.ctx, 'decode_guard', None)
                    guard = decode_guard(width, height) if decode_guard else nullcontext()
                    with guard:
                        source.draft('RGB', (self.cfg.prepared_max_side, self.cfg.prepared_max_side))
                        source.thumbnail((self.cfg.prepared_max_side, self.cfg.prepared_max_side), Image.Resampling.LANCZOS)
                        image = ImageOps.exif_transpose(source).convert('RGBA')
                        if image.getchannel('A').getextrema()[1] == 0:
                            raise ValueError('Ảnh hoàn toàn trong suốt')
                        canvas = Image.new('RGBA', image.size, (160, 160, 160, 255))
                        image = Image.alpha_composite(canvas, image).convert('RGB')
            # Lossless temporary input: do not add JPEG artifacts before AI detection.
            key = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            path = self.ctx.prepared_dir / f'{key}.png'
            if not path.is_file():
                temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
                image.save(temporary, format='PNG', compress_level=1)
                os.replace(temporary, path)
            result = {'image_url': url, 'status': 'prepared', 'content_key': key,
                'prepared_path': str(path), 'width': image.width, 'height': image.height,
                'original_width': width, 'original_height': height, 'prepare_spec': self.cfg.prepared_max_side,
                'download_seconds': round(time.monotonic() - started, 4), 'source': 'download'}
        except Exception as error:
            result = {'image_url': url, 'status': 'download_error',
                'note': 'Không tải/đọc được ảnh: ' + type(error).__name__ + ': ' + str(error)[:300],
                'download_seconds': round(time.monotonic() - started, 4), 'source': 'download'}
        atomic_json(self.url_path(url), result)
        return result


# %% PP-OCRv6 ONNX: DB text detection and CTC recognition
def ordered_quad(points):
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    xs = points[np.argsort(points[:, 0])]
    left, right = xs[:2], xs[2:]
    left = left[np.argsort(left[:, 1])]
    right = right[np.argsort(right[:, 1])]
    return np.array([left[0], right[0], right[1], left[1]], dtype=np.float32)


def normalized_box(points, width, height):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    return [round(float(v), 2) for v in [max(0, x1) / width * 1000, max(0, y1) / height * 1000,
            min(width, x2) / width * 1000, min(height, y2) / height * 1000]]


def crop_normalized(image, box, padding=.15):
    w, h = image.size
    x1, y1, x2, y2 = [box[0] * w / 1000, box[1] * h / 1000, box[2] * w / 1000, box[3] * h / 1000]
    dx, dy = (x2 - x1) * padding, (y2 - y1) * padding
    return image.crop((max(0, int(x1 - dx)), max(0, int(y1 - dy)),
                       min(w, math.ceil(x2 + dx)), min(h, math.ceil(y2 + dy))))


class OCRReader:
    def __init__(self, assets, cfg):
        import cv2
        import onnxruntime as ort
        import yaml
        self.cfg, self.cv2 = cfg, cv2
        options = ort.SessionOptions()
        options.intra_op_num_threads = cfg.ort_threads_per_worker
        options.inter_op_num_threads = 1
        self.det = ort.InferenceSession(assets['ocr_det']['inference.onnx'], options, providers=['CPUExecutionProvider'])
        self.rec = ort.InferenceSession(assets['ocr_rec']['inference.onnx'], options, providers=['CPUExecutionProvider'])
        det_spec = yaml.safe_load(Path(assets['ocr_det']['inference.yml']).read_text(encoding='utf-8'))
        rec_spec = yaml.safe_load(Path(assets['ocr_rec']['inference.yml']).read_text(encoding='utf-8'))
        self.det_pp = det_spec['PostProcess']
        characters = rec_spec['PostProcess']['character_dict']
        self.characters = ['blank'] + characters + ([] if ' ' in characters else [' '])
        self.rec_height = 48
        self.det_input = self.det.get_inputs()[0].name
        self.rec_input = self.rec.get_inputs()[0].name
        self.mean = np.array([.485, .456, .406], dtype=np.float32)
        self.std = np.array([.229, .224, .225], dtype=np.float32)

    def detect(self, bgr, side_limit=None):
        import pyclipper
        cv2 = self.cv2
        h, w = bgr.shape[:2]
        ratio = min(1., (side_limit or self.cfg.ocr_det_side) / max(h, w))
        rh, rw = max(32, round(h * ratio / 32) * 32), max(32, round(w * ratio / 32) * 32)
        pixels = cv2.resize(bgr, (rw, rh)).astype(np.float32) / 255.
        pixels = ((pixels - self.mean) / self.std).transpose(2, 0, 1)[None]
        output = self.det.run(None, {self.det_input: pixels})[0]
        probability = np.asarray(output).squeeze()
        if probability.ndim != 2 or not np.isfinite(probability).all():
            raise RuntimeError(f'OCR detector output không hợp lệ: {output.shape}')
        mask = (probability > self.det_pp.get('thresh', .2)).astype(np.uint8) * 255
        contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        found = []
        for contour in contours[:self.det_pp.get('max_candidates', 3000)]:
            rect = cv2.minAreaRect(contour)
            if min(rect[1]) < 3:
                continue
            quad = ordered_quad(cv2.boxPoints(rect))
            xmin, ymin = np.floor(quad.min(axis=0)).astype(int)
            xmax, ymax = np.ceil(quad.max(axis=0)).astype(int)
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(mask.shape[1] - 1, xmax), min(mask.shape[0] - 1, ymax)
            if xmax <= xmin or ymax <= ymin:
                continue
            region = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
            cv2.fillPoly(region, [(quad - [xmin, ymin]).astype(np.int32)], 1)
            score = float(cv2.mean(probability[ymin:ymax + 1, xmin:xmax + 1], region)[0])
            if score < self.det_pp.get('box_thresh', .45):
                continue
            area, perimeter = abs(cv2.contourArea(quad)), cv2.arcLength(quad, True)
            if perimeter <= 0:
                continue
            offset = pyclipper.PyclipperOffset()
            offset.AddPath(quad.astype(int).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            expanded = offset.Execute(area * self.det_pp.get('unclip_ratio', 1.4) / perimeter)
            if len(expanded) != 1:
                continue
            quad = ordered_quad(cv2.boxPoints(cv2.minAreaRect(np.asarray(expanded[0], dtype=np.float32))))
            quad[:, 0] = np.clip(quad[:, 0] / mask.shape[1] * w, 0, w - 1)
            quad[:, 1] = np.clip(quad[:, 1] / mask.shape[0] * h, 0, h - 1)
            found.append((score, quad))
        truncated = len(found) > self.cfg.ocr_max_boxes
        found = sorted(found, key=lambda item: item[0], reverse=True)[:self.cfg.ocr_max_boxes]
        found.sort(key=lambda item: (float(item[1][:, 1].mean()), float(item[1][:, 0].mean())))
        return found, truncated

    def rectify(self, bgr, quad):
        cv2 = self.cv2
        width = max(2, round(max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[2] - quad[3]))))
        height = max(2, round(max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2]))))
        transform = cv2.getPerspectiveTransform(quad.astype(np.float32),
                    np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32))
        crop = cv2.warpPerspective(bgr, transform, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return np.rot90(crop) if height / width >= 1.5 else crop

    def recognize(self, crops):
        if not crops:
            return []
        cv2 = self.cv2
        result = [None] * len(crops)
        order = sorted(range(len(crops)), key=lambda k: crops[k].shape[1] / crops[k].shape[0])
        for start in range(0, len(order), self.cfg.ocr_rec_batch):
            indices = order[start:start + self.cfg.ocr_rec_batch]
            max_ratio = max(crops[k].shape[1] / crops[k].shape[0] for k in indices)
            width = min(1600, max(320, math.ceil(self.rec_height * max_ratio)))
            batch = np.zeros((len(indices), 3, self.rec_height, width), dtype=np.float32)
            for j, k in enumerate(indices):
                crop = crops[k]
                resized_width = min(width, max(1, math.ceil(self.rec_height * crop.shape[1] / crop.shape[0])))
                resized = cv2.resize(crop, (resized_width, self.rec_height)).astype(np.float32) / 255.
                batch[j, :, :, :resized_width] = ((resized - .5) / .5).transpose(2, 0, 1)
            output = np.asarray(self.rec.run(None, {self.rec_input: batch})[0])
            if output.ndim != 3 or output.shape[0] != len(indices) or output.shape[-1] != len(self.characters):
                raise RuntimeError(f'OCR recognizer shape/vocab mismatch: {output.shape} vs {len(self.characters)}')
            if not np.isfinite(output).all():
                raise RuntimeError('OCR recognizer trả NaN/Inf')
            if output.min() < 0 or output.max() > 1.001:
                logits = output - output.max(axis=-1, keepdims=True)
                output = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
            for j, k in enumerate(indices):
                ids = output[j].argmax(-1)
                scores = output[j].max(-1)
                selected = [t for t, token in enumerate(ids) if token != 0 and (t == 0 or token != ids[t - 1])]
                text = ''.join(self.characters[int(ids[t])] for t in selected)
                result[k] = (text, float(scores[selected].mean()) if selected else 0.)
        return result

    def read(self, image, side_limit=None):
        bgr = np.asarray(image)[:, :, ::-1].copy()
        detections, truncated = self.detect(bgr, side_limit=side_limit)
        crops = [self.rectify(bgr, quad) for _, quad in detections]
        recognized = self.recognize(crops)
        lines = []
        for (det_score, quad), (text, rec_score) in zip(detections, recognized):
            if text.strip() and rec_score >= self.cfg.ocr_min_score:
                lines.append({'text': text.strip(), 'score': round(rec_score, 4),
                    'det_score': round(det_score, 4), 'bbox': normalized_box(quad, image.width, image.height)})
        return lines, truncated


# %% Body detector: pinned NudeNet 320n ONNX, bounded CPU batches
class BodyDetector:
    """Own ONNX adapter; model/label contract from NudeNet 3.4.2 (AGPL-3.0).

    The upstream file-input path converts BGR to RGB then swapRB=True back to
    BGR. Preserve that effective network input, plus bottom/right zero padding.
    No runtime import of nudenet, ultralytics or arbitrary wheel code.
    """
    def __init__(self, model_path, cfg):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = cfg.ort_threads_per_worker
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.cfg = cfg

    @staticmethod
    def preprocess(image):
        import cv2
        rgb = np.asarray(image.convert('RGB'))
        height, width = rgb.shape[:2]
        side = max(width, height)
        canvas = np.zeros((side, side, 3), dtype=np.uint8)
        canvas[:height, :width] = rgb[:, :, ::-1]
        resized = cv2.resize(canvas, (320, 320), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(resized.transpose(2, 0, 1), dtype=np.float32) / 255.

    @staticmethod
    def decode(output, size, limit=4):
        import cv2
        raw = np.asarray(output)
        if raw.ndim != 2 or raw.shape[0] != 4 + len(BODY_LABELS) or not np.isfinite(raw).all():
            raise RuntimeError('NudeNet output schema/values do not match the pinned model')
        width, height = size
        if width <= 0 or height <= 0:
            raise ValueError('Invalid image size for body detector')
        scale = max(width, height) / 320.
        scores = raw[4:].max(axis=0)
        classes = raw[4:].argmax(axis=0)
        detections = []
        for class_id, name in enumerate(BODY_LABELS):
            if name not in BODY_TARGET_CLASSES:
                continue
            indices = np.flatnonzero((classes == class_id) & (scores >= .25))
            boxes, confidence = [], []
            for index in indices:
                cx, cy, bw, bh = raw[:4, index] * scale
                left, top = max(0., cx - bw / 2), max(0., cy - bh / 2)
                right, bottom = min(float(width), cx + bw / 2), min(float(height), cy + bh / 2)
                if right <= left or bottom <= top:
                    continue
                boxes.append([float(left), float(top), float(right-left), float(bottom-top)])
                confidence.append(float(scores[index]))
            if not boxes:
                continue
            # Class-aware NMS preserves overlapping belly/chest findings.
            for index in np.asarray(cv2.dnn.NMSBoxes(boxes, confidence, .25, .45)).reshape(-1):
                left, top, bw, bh = boxes[int(index)]
                detections.append({'class': name, 'det_score': round(confidence[int(index)], 5),
                    'bbox': [round(left / width * 1000), round(top / height * 1000),
                             round((left+bw) / width * 1000), round((top+bh) / height * 1000)]})
        detections.sort(key=lambda item: item['det_score'], reverse=True)
        return detections[:limit], len(detections) > limit

    def detect_batch(self, images):
        answers = []
        for start in range(0, len(images), self.cfg.batch_size):
            batch = images[start:start + self.cfg.batch_size]
            pixels = np.stack([self.preprocess(image) for image in batch])
            outputs = self.session.run(None, {self.input_name: pixels})[0]
            if len(outputs) != len(batch):
                raise RuntimeError('NudeNet batch size does not match input')
            answers.extend(self.decode(value, image.size, self.cfg.body_max_crops)
                           for value, image in zip(outputs, batch))
        return answers


# %% Small neural models: YuNet, SigLIP2, BERT NER and Community Forensics
class ModelBundle:
    """One independent bundle per GPU; CPU mode exists for smoke tests."""
    def __init__(self, ctx, assets, device='cuda:0'):
        import cv2
        import torch
        import timm
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoModelForTokenClassification, AutoProcessor, AutoTokenizer
        from huggingface_hub import snapshot_download
        self.ctx, self.cfg, self.torch = ctx, ctx.cfg, torch
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        self.ocr = OCRReader(assets, self.cfg)
        self.body = BodyDetector(assets['body']['model'], self.cfg) if self.cfg.body_enabled else None
        self.face = cv2.FaceDetectorYN.create(
            assets['face']['models/face_detection_yunet/face_detection_yunet_2023mar.onnx'], '',
            (320, 320), self.cfg.face_min_score, .3, 5000)
        repo, revision = MODEL_SPECS['style']
        # Load tokenizers from a pinned local snapshot. Transformers 4.57's
        # Mistral regex probe otherwise queries model_info even in offline mode.
        patterns = ['*.json', '*.model', 'vocab.txt', 'merges.txt', 'model.safetensors']
        local_style = snapshot_download(repo, revision=revision, cache_dir=ctx.assets_dir, allow_patterns=patterns)
        self.style_processor = AutoProcessor.from_pretrained(local_style, local_files_only=True,
                                                            trust_remote_code=False)
        self.style_model = AutoModel.from_pretrained(local_style, local_files_only=True,
            use_safetensors=True, trust_remote_code=False, dtype=self.dtype).to(self.device).eval()
        repo, revision = MODEL_SPECS['ner']
        local_ner = snapshot_download(repo, revision=revision, cache_dir=ctx.assets_dir, allow_patterns=patterns)
        self.ner_tokenizer = AutoTokenizer.from_pretrained(local_ner, local_files_only=True,
                                                          use_fast=True, trust_remote_code=False)
        self.ner_model = AutoModelForTokenClassification.from_pretrained(local_ner,
            local_files_only=True, use_safetensors=True, trust_remote_code=False,
            dtype=self.dtype).to(self.device).eval()
        # A second small NER provides complementary evidence for isolated names.
        # Initialize from a local pinned backbone config; never fetch a moving
        # backbone or redundant pretrained backbone weights through GLiNER.
        from gliner import GLiNER
        verifier_config = read_json(assets['name_verify']['gliner_config.json'])
        verifier_config['model_name'] = str(Path(assets['name_backbone']['config.json']).parent)
        self.name_verifier = GLiNER.from_config(verifier_config, backbone_from_pretrained=False,
            cache_dir=ctx.assets_dir, map_location='cpu')
        state = torch.load(assets['name_verify']['pytorch_model.bin'], map_location='cpu', weights_only=True)
        self.name_verifier.model.load_state_dict(state, strict=True)
        self.name_verifier = self.name_verifier.to(device=self.device, dtype=self.dtype).eval()
        del state
        # Authors' architecture, with NO redundant ImageNet weight download.
        self.ai_model = timm.create_model('vit_small_patch16_224.augreg_in21k_ft_in1k',
                                           pretrained=False, num_classes=1)
        state = load_file(assets['ai']['model.safetensors'], device='cpu')
        if not state or not all(key.startswith('vit.') for key in state):
            raise RuntimeError('Community Forensics checkpoint không đúng kiến trúc đã kiểm tra')
        self.ai_model.load_state_dict({key[4:]: value for key, value in state.items()}, strict=True)
        self.ai_model = self.ai_model.to(device=self.device, dtype=self.dtype).eval()
        del state
        self.prompt_names, texts = [], []
        for bank, mapping in [('global', STYLE_PROMPTS), ('face', FACE_PROMPTS), ('body', BODY_PROMPTS)]:
            for group, prompts in mapping.items():
                for text in prompts:
                    self.prompt_names.append((bank, group))
                    texts.append(text)
        tokens = self.style_processor(text=texts, padding='max_length', truncation=True, return_tensors='pt')
        tokens = {key: value.to(self.device) for key, value in tokens.items() if key in {'input_ids', 'attention_mask'}}
        with torch.inference_mode():
            features = self.as_tensor(self.style_model.get_text_features(**tokens)).float()
            self.text_features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        # The text descriptions are fixed. Retain only the vision tower afterwards.
        self.vision_model = self.style_model.vision_model
        del self.style_model
        ctx.log(f'[MODELS_READY] device={self.device} dtype={self.dtype}; OCR/YuNet/NudeNet=CPU; body={self.cfg.body_enabled}')

    @staticmethod
    def as_tensor(output):
        return output.pooler_output if hasattr(output, 'pooler_output') else output

    def style_scores(self, images, bank):
        if not images:
            return []
        torch, all_scores = self.torch, []
        banks = (bank,) if isinstance(bank, str) else tuple(bank)
        for start in range(0, len(images), self.cfg.vision_batch_size):
            batch = images[start:start + self.cfg.vision_batch_size]
            values = self.style_processor(images=batch, return_tensors='pt')['pixel_values'].to(self.device, dtype=self.dtype)
            with torch.inference_mode():
                features = self.as_tensor(self.vision_model(pixel_values=values, return_dict=True)).float()
                features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                cosine = (features @ self.text_features.T).cpu().numpy()
            if not np.isfinite(cosine).all():
                raise RuntimeError('SigLIP2 similarity có NaN/Inf')
            for row in cosine:
                grouped = {name: {} for name in banks}
                for column, (which, group) in enumerate(self.prompt_names):
                    if which in grouped:
                        grouped[which][group] = max(grouped[which].get(group, -1.), float(row[column]))
                values = {name: {key: round(value, 5) for key, value in scores.items()}
                          for name, scores in grouped.items()}
                all_scores.append(values[banks[0]] if isinstance(bank, str) else values)
        return all_scores

    def detect_faces(self, image):
        import cv2
        ratio = min(1., self.cfg.face_detect_side / max(image.size))
        small = image.resize((max(32, round(image.width * ratio)), max(32, round(image.height * ratio))))
        bgr = np.asarray(small)[:, :, ::-1].copy()
        self.face.setInputSize((small.width, small.height))
        _, found = self.face.detect(bgr)
        faces = []
        if found is not None:
            for item in found:
                x, y, w, h = map(float, item[:4])
                if min(w / ratio, h / ratio) < self.cfg.min_face_pixels:
                    continue
                box = normalized_box([[x, y], [x + w, y + h]], small.width, small.height)
                if box[2] > box[0] and box[3] > box[1]:
                    faces.append({'bbox': box, 'det_score': round(float(item[-1]), 4)})
        faces.sort(key=lambda f: (f['bbox'][2] - f['bbox'][0]) * (f['bbox'][3] - f['bbox'][1]), reverse=True)
        return faces[:self.cfg.max_face_crops], len(faces) > self.cfg.max_face_crops

    def _ner_names_raw(self, lines):
        """Return PER entities in original OCR character coordinates, no generated text."""
        torch = self.torch
        answers = [[] for _ in lines]
        for start in range(0, len(lines), self.cfg.ner_batch_size):
            batch = lines[start:start + self.cfg.ner_batch_size]
            encoded = self.ner_tokenizer(batch, padding=True, truncation=True, max_length=128,
                return_offsets_mapping=True, return_tensors='pt')
            offsets = encoded.pop('offset_mapping').numpy()
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.inference_mode():
                probs = self.ner_model(**encoded).logits.float().softmax(-1).cpu().numpy()
            for row_index, text in enumerate(batch):
                active = []
                entities = []

                def finish():
                    if active:
                        left, right = active[0][0], active[-1][1]
                        entities.append({'text': text[left:right], 'score': round(float(np.mean([x[2] for x in active])), 4),
                                         'char_start': int(left), 'char_end': int(right)})
                        active.clear()

                for token_index, (left, right) in enumerate(offsets[row_index]):
                    if right <= left:
                        finish()
                        continue
                    label_id = int(probs[row_index, token_index].argmax())
                    label = self.ner_model.config.id2label[label_id]
                    if label == 'B-PER':
                        finish()
                        active.append((int(left), int(right), probs[row_index, token_index, label_id]))
                    elif label == 'I-PER':
                        active.append((int(left), int(right), probs[row_index, token_index, label_id]))
                    else:
                        finish()
                finish()
                answers[start + row_index] = entities
        return answers

    def human_names(self, lines):
        """Keep OCR offsets; recover sparse/all-cap names with bounded NER context.

        Context is only a linguistic probe. Every returned name is an exact
        substring of the original OCR, and visual/layout filters still decide.
        """
        answers = self._ner_names_raw(lines)
        probes, mapping = [], []
        for index, (text, entities) in enumerate(zip(lines, answers)):
            words = text_words(text)
            if not 1 <= len(words) <= 5 or len(text) > 64:
                continue
            if all(word in GENERIC_NAME_WORDS for word in words):
                continue
            reliable = any(entity['score'] >= self.cfg.ner_min_score
                           and whole_name_span(text, entity) for entity in entities)
            if reliable:
                continue
            variant = text.title() if text.isupper() or text.islower() else text
            if len(variant) != len(text):
                variant = text
            prefix = 'The person name is '
            probes.append(prefix + variant + '.')
            mapping.append((index, len(prefix)))
        for (index, prefix_size), entities in zip(mapping, self._ner_names_raw(probes)):
            original = lines[index]
            for entity in entities:
                left, right = entity['char_start'] - prefix_size, entity['char_end'] - prefix_size
                if not 0 <= left < right <= len(original):
                    continue
                candidate = {**entity, 'text': original[left:right], 'char_start': left, 'char_end': right,
                             'source': 'context_ner'}
                if entity['score'] >= self.cfg.ner_context_min_score and whole_name_span(original, candidate):
                    answers[index].append(candidate)
        for index, entities in enumerate(answers):
            unique = {}
            for entity in entities:
                key = (entity['char_start'], entity['char_end'])
                if key not in unique or entity['score'] > unique[key]['score']:
                    unique[key] = entity
            answers[index] = list(unique.values())
        return answers

    def recover_name_ocr(self, image, feature, style):
        """At most two extra views, only when a sparse named layout was found."""
        positive = max(style.get(key, -1.) for key in ['name_design', 'monogram_design', 'pet_name_design'])
        negative = max(style.get(key, -1.) for key in ['brand_logo', 'public_poster', 'generic_text', 'sticker_pattern'])
        lines = feature['ocr']
        if (not self.cfg.ocr_recovery_passes or len(lines) > 2 or positive < negative + self.cfg.name_context_margin):
            return
        if any(sum(ch.isalpha() for ch in line['text']) >= 3 and line['score'] >= .85 for line in lines):
            return  # Legible OCR with weak NER needs a name policy, not another OCR pass.
        views = [(0., .12, 1., .88), (0., .48, 1., 1.)]
        for x1, y1, x2, y2 in views[:self.cfg.ocr_recovery_passes]:
            if y1 > .4 and style.get('monogram_design', -1.) > negative + self.cfg.name_context_margin:
                line = self.monogram_ink_text(image)
                feature['ocr_recovery_views'] = feature.get('ocr_recovery_views', 0) + 1
                if line and not any(text_words(old['text']) == text_words(line['text']) for old in lines):
                    lines.append(line)
                continue
            roi = image.crop((round(x1*image.width), round(y1*image.height), round(x2*image.width), round(y2*image.height)))
            roi = ImageOps.autocontrast(ImageOps.grayscale(roi)).convert('RGB')
            recovered, cut = self.ocr.read(roi, side_limit=max(self.cfg.ocr_det_side, 1280))
            feature['ocr_boxes_truncated'] |= cut
            feature['ocr_recovery_views'] = feature.get('ocr_recovery_views', 0) + 1
            for line in recovered:
                box = line['bbox']
                line = {**line, 'bbox': [1000*x1+box[0]*(x2-x1), 1000*y1+box[1]*(y2-y1),
                                       1000*x1+box[2]*(x2-x1), 1000*y1+box[3]*(y2-y1)],
                        'source': 'bounded_ocr_recovery'}
                if not any(text_words(old['text']) == text_words(line['text'])
                           and box_iou(old['bbox'], line['bbox']) > .2 for old in lines):
                    lines.append(line)
            if len(lines) >= self.cfg.ocr_max_boxes:
                feature['ocr_boxes_truncated'] = True
                break
        feature['ocr'] = sorted(lines[:self.cfg.ocr_max_boxes], key=lambda line: (line['bbox'][1], line['bbox'][0]))

    def monogram_ink_text(self, image):
        """Separate dark cursive text from a pale initial; one recognizer crop."""
        x0, y0 = round(image.width*.08), round(image.height*.30)
        roi = image.crop((x0, y0, round(image.width*.92), round(image.height*.70)))
        gray = np.asarray(ImageOps.grayscale(roi))
        ink = gray < min(235., float(np.quantile(gray, .003)) + 25.)
        ys, xs = np.where(ink)
        if len(xs) < 10:
            return None
        left, top = max(0, int(xs.min())-8), max(0, int(ys.min())-8)
        right, bottom = min(roi.width, int(xs.max())+9), min(roi.height, int(ys.max())+9)
        if right-left < 1.8*(bottom-top) or bottom-top < 8:
            return None
        crop = ImageOps.autocontrast(ImageOps.grayscale(roi.crop((left, top, right, bottom)))).convert('RGB')
        text, score = self.ocr.recognize([np.asarray(crop)[:, :, ::-1].copy()])[0]
        if score < self.cfg.ocr_min_score or sum(ch.isalpha() for ch in text) < 3:
            return None
        return {'text': text.strip(), 'score': round(score, 4), 'det_score': None,
                'bbox': [1000*(x0+left)/image.width, 1000*(y0+top)/image.height,
                         1000*(x0+right)/image.width, 1000*(y0+bottom)/image.height],
                'source': 'monogram_ink_recognition'}

    def ai_scores(self, images):
        """p(fake). Authors' test transform: Resize(short side=256), CenterCrop(224), ImageNet norm."""
        torch, scores = self.torch, []
        mean = np.array([.485, .456, .406], dtype=np.float32)
        std = np.array([.229, .224, .225], dtype=np.float32)
        for start in range(0, len(images), self.cfg.vision_batch_size):
            pixels = []
            for image in images[start:start + self.cfg.vision_batch_size]:
                scale = 256 / min(image.size)
                resized = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BILINEAR)
                left, top = (resized.width - 224) // 2, (resized.height - 224) // 2
                crop = np.asarray(resized.crop((left, top, left + 224, top + 224))).astype(np.float32) / 255.
                pixels.append(((crop - mean) / std).transpose(2, 0, 1))
            values = torch.from_numpy(np.stack(pixels)).to(device=self.device, dtype=self.dtype)
            with torch.inference_mode():
                out = self.ai_model(values).float().sigmoid().flatten().cpu().numpy()
            if len(out) != len(pixels) or not np.isfinite(out).all():
                raise RuntimeError('Community Forensics output không hợp lệ')
            scores.extend(round(float(x), 5) for x in out)
        return scores

    def process(self, items):
        started = time.monotonic()
        images, features, valid_items = [], [], []
        failures = []
        for item in items:
            try:
                with Image.open(item['prepared_path']) as source:
                    image = source.convert('RGB')
                ocr_start = time.monotonic()
                lines, text_cut = self.ocr.read(image)
                faces, face_cut = self.detect_faces(image)
                features.append({'content_key': item['content_key'], 'status': 'ok', 'ocr': lines,
                    'faces': faces, 'ocr_boxes_truncated': text_cut, 'face_crops_truncated': face_cut,
                    'width': image.width, 'height': image.height,
                    'cpu_seconds': round(time.monotonic() - ocr_start, 4)})
                images.append(image)
                valid_items.append(item)
            except (OSError, ValueError) as error:
                # Decoder/image-specific errors are terminal, never retried.
                failures.append({'content_key': item['content_key'], 'status': 'model_error',
                    'note': f'Không đọc được ảnh đã chuẩn bị: {type(error).__name__}: {str(error)[:200]}'})
        if not images:
            return failures
        # Runtime/model/schema failures propagate and stop the job instead of failing thousands of images.
        # Global body context shares the same vision forward as old style scores.
        style_banks = self.style_scores(images, ('global', 'body'))
        styles = [scores['global'] for scores in style_banks]
        body_indices = [i for i, scores in enumerate(style_banks)
                        if self.body and body_scan_candidate(scores['body'], self.cfg)]
        body_results = dict(zip(body_indices, self.body.detect_batch([images[i] for i in body_indices]))) if body_indices else {}
        for index, (feature, scores) in enumerate(zip(features, style_banks)):
            bodies, truncated = body_results.get(index, ([], False))
            feature.update(body_style_scores=scores['body'], bodies=bodies, body_crops_truncated=truncated,
                           body_scan_performed=index in body_results)
        if self.body:
            self.ctx.log(f'[BODY_SCAN] images={len(images)} scanned={len(body_indices)} regions={sum(len(f[0]) for f in body_results.values())}')
        for image, feature, style in zip(images, features, styles):
            self.recover_name_ocr(image, feature, style)
        flat_lines = [(k, j, line['text']) for k, feature in enumerate(features) for j, line in enumerate(feature['ocr'])
                      if sum(ch.isalpha() for ch in line['text']) >= 2 and len(line['text']) <= 100]
        for feature in features:
            feature['ner_skipped_long_lines'] = any(len(line['text']) > 100 for line in feature['ocr'])
        named = self.human_names([text for _, _, text in flat_lines])
        for (image_index, line_index, _), entities in zip(flat_lines, named):
            features[image_index]['ocr'][line_index]['entities'] = entities
        for feature in features:
            text = '\n'.join(line['text'] for line in feature['ocr'])
            if text.strip():
                with self.torch.inference_mode():
                    entities = self.name_verifier.predict_entities(text, NAME_ENTITY_TYPES, threshold=.30)
                merge_verified_names(feature, text, entities)
        crops, crop_map = [], []
        for image_index, (image, feature, style) in enumerate(zip(images, features, styles)):
            feature['style_scores'] = style
            for face_index, face in enumerate(feature['faces']):
                crop = crop_normalized(image, face['bbox'], padding=.15)
                if min(crop.size) >= 8:
                    crops.append(crop)
                    crop_map.append((image_index, face_index))
        body_crop_map = []
        face_crop_count = len(crops)
        for image_index, (image, feature) in enumerate(zip(images, features)):
            for body_index, body in enumerate(feature['bodies']):
                crop = crop_normalized(image, body['bbox'], padding=.12)
                if min(crop.size) >= 8:
                    crops.append(crop)
                    body_crop_map.append((image_index, body_index))
        crop_scores = self.style_scores(crops, ('face', 'body'))
        face_styles = [score['face'] for score in crop_scores[:face_crop_count]]
        for (image_index, body_index), score in zip(body_crop_map, crop_scores[face_crop_count:]):
            features[image_index]['bodies'][body_index]['style_scores'] = score['body']
        ai_crops, ai_map = [], []
        for crop, (image_index, face_index), style in zip(crops[:face_crop_count], crop_map, face_styles):
            face = features[image_index]['faces'][face_index]
            face['style_scores'] = style
            # AI model only on plausible photographic HUMAN faces, never on every image.
            plausible_photo = (max(style, key=style.get) == 'human_photo'
                               or plausible_photo_cutout(features[image_index]['style_scores'], style))
            if plausible_photo and min(crop.size) >= self.cfg.min_auth_crop_side:
                ai_crops.append(crop)
                ai_map.append((image_index, face_index))
        for (image_index, face_index), score in zip(ai_map, self.ai_scores(ai_crops)):
            features[image_index]['faces'][face_index]['ai_probability'] = score
        elapsed = time.monotonic() - started
        for item, image, feature in zip(valid_items, images, features):
            feature['model_seconds_allocated'] = round(elapsed / len(items), 4)
            feature['worker'] = str(self.device)
            feature['feature_signature'] = self.ctx.feature_signature
            if self.cfg.draw_annotations:
                draw_raw_boxes(image, feature, self.ctx.box_dir / (item['content_key'] + '.jpg'))
        return features + failures


# %% Explicit label policy: no model-generated conclusion or JSON parsing
def merge_verified_names(feature, text, entities):
    """Map literal GLiNER spans back to OCR lines, preserving source offsets.

    Non-name classes remain in the raw feature for inspection; they are never
    promoted to a name. Partial-word spans still face whole_name_span checks.
    """
    feature['name_verifier_entities'] = entities
    cursor = 0
    for line in feature.get('ocr', []):
        left, right = cursor, cursor + len(line['text'])
        if text[left:right] != line['text']:
            raise ValueError('Name verifier text differs from original OCR')
        for entity in entities:
            if entity['label'] not in {'person', 'pet name'}:
                continue
            start, end = max(left, entity['start']), min(right, entity['end'])
            if end > start:
                line.setdefault('entities', []).append({'text': text[start:end], 'score': float(entity['score']),
                    'char_start': start-left, 'char_end': end-left, 'source': 'gliner',
                    'entity_type': entity['label']})
        cursor = right + 1


def text_words(text):
    return re.findall(r'[^\W\d_]+', unicodedata.normalize('NFKC', text).casefold(), flags=re.UNICODE)


def whole_name_span(text, entity):
    """A subword such as Ma inside Mahjong is not a complete person name."""
    left, right = entity.get('char_start'), entity.get('char_end')
    if left is None or right is None:
        left = text.find(entity.get('text', ''))
        right = left + len(entity.get('text', ''))
    if not 0 <= left < right <= len(text) or text[left:right] != entity.get('text'):
        return False
    if left and text[left-1].isalnum() or right < len(text) and text[right].isalnum():
        return False
    return sum(ch.isalpha() for ch in entity['text']) >= 2


def box_iou(first, second):
    intersection = max(0., min(first[2], second[2])-max(first[0], second[0])) * max(0., min(first[3], second[3])-max(first[1], second[1]))
    area_first = max(0., first[2]-first[0]) * max(0., first[3]-first[1])
    area_second = max(0., second[2]-second[0]) * max(0., second[3]-second[1])
    return intersection / max(area_first + area_second - intersection, 1e-6)


def name_decisions(feature, cfg):
    global_scores = feature.get('style_scores', {})
    name_score = max(global_scores.get(key, -1.) for key in ['name_design', 'monogram_design', 'pet_name_design'])
    negatives = {key: global_scores.get(key, -1.) for key in ['fine_art', 'religious_art',
                 'public_poster', 'brand_logo', 'generic_text', 'artist_credit', 'sticker_pattern']}
    negative_kind = max(negatives, key=negatives.get)
    margin = name_score - negatives[negative_kind]
    decisions, signatures, review = [], [], []
    for line in feature.get('ocr', []):
        box = line['bbox']
        corner = (box[0] < 220 and box[2] < 400) or (box[0] > 600 and box[2] > 780)
        short_corner = corner and box[1] > 680 and box[3] - box[1] < 100
        signature = short_corner and len(text_words(line['text'])) <= 4 and (
            max(global_scores.get('fine_art', -1.), global_scores.get('artist_credit', -1.)) >= name_score - .005)
        if signature or re.search(r'©|copyright|all rights reserved|signed by', line['text'], flags=re.I):
            signatures.append({'text': line['text'], 'bbox': box})
            signature = True
        entities = list(line.get('entities', []))
        # Some isolated recipient/pet names are O/LOC to a news-domain NER model.
        # A strong named-layout signal + a legible whole OCR line supplies a
        # separate, inspectable candidate. Never invent an unreadable name.
        raw = line['text']
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip(' !?.,:;'))
        candidate = raw[left:right]
        candidate_words = text_words(candidate)
        # A fallback must look like a short proper-name caption, not just any
        # readable phrase in decorative lettering.
        specific_layout = max(global_scores.get('monogram_design', -1.), global_scores.get('pet_name_design', -1.))
        proper_case = all(word[0].isupper() for word in re.findall(r"[^\W\d_][^\W\d_’'-]*", candidate)
                          if word.casefold() not in {'and', 'de', 'van', 'von'})
        strong_layout = (name_score - max(negatives.values(), default=-1.) >= .025
                         or specific_layout - max(negatives.values(), default=-1.) >= .005
                         or ('&' in candidate and margin >= .005))
        plausible_line = (1 <= len(candidate_words) <= 3 and 3 <= sum(ch.isalpha() for ch in candidate) <= 30
                          and not any(ch.isdigit() for ch in candidate)
                          and proper_case
                          and all(word not in GENERIC_NAME_WORDS for word in candidate_words if word != 'and'))
        if (strong_layout and plausible_line and line.get('score', 0) >= .85 and not signature
                and not any(whole_name_span(raw, entity) and entity['score'] >= cfg.ner_min_score for entity in entities)):
            entities.append({'text': candidate, 'char_start': left, 'char_end': right,
                             'score': line['score'], 'source': 'visual_name_layout'})
        # A recipient caption may be part of a long line that generic short-line
        # NER probing intentionally skips. Require a literal dedication marker.
        dedication = re.compile(
            r"\b(?:thank\s+you[,\s]+(?:coach|teacher|mr|mrs|ms|miss)|dear|recipient)\s*[:\-]?\s+"
            r"([^\W\d_][^\W\d_’'-]*(?:\s+[^\W\d_][^\W\d_’'-]*){0,2})", flags=re.I)
        if margin >= cfg.name_context_margin and line.get('score', 0) >= .85 and not signature:
            for match in dedication.finditer(raw):
                name = match.group(1)
                if name[0].isupper() and 3 <= sum(ch.isalpha() for ch in name) <= 40:
                    entities.append({'text': name, 'char_start': match.start(1), 'char_end': match.end(1),
                                     'score': line['score'], 'source': 'recipient_caption'})
        for entity in entities:
            words = text_words(entity['text'])
            generic = not words or all(word in GENERIC_NAME_WORDS for word in words)
            area = max(0., box[2]-box[0]) * max(0., box[3]-box[1]) / 1_000_000
            tiny_background = area < cfg.name_min_box_area and margin < .04
            effective_margin = margin
            minimum_score = cfg.name_verify_min_score if entity.get('source') == 'gliner' else cfg.ner_min_score
            if area >= .01 and entity['score'] >= minimum_score and entity.get('source') != 'visual_name_layout':
                effective_margin = max(margin, global_scores.get('photo_composite', -1.) - negatives[negative_kind])
            self_identification = bool(re.fullmatch(r'\s*I\s+AM\s+' + re.escape(entity['text']) + r'[.!\s]*', raw, flags=re.I))
            if self_identification and entity['score'] >= cfg.ner_context_min_score and not generic:
                # A separate "I AM Olivia Rose" line can coexist with many
                # generic affirmations. The name must still be recognized.
                effective_margin = name_score - max((value for key,value in negatives.items() if key != 'generic_text'), default=-1.)
            if not whole_name_span(line['text'], entity):
                accepted, reason = False, 'partial_word_or_single_initial'
            elif signature:
                accepted, reason = False, 'artist_signature_or_copyright'
            elif len(raw) > 40 and re.search(r'[—–-]\s*$', raw[:entity.get('char_start', 0)]) and re.search(r'["“”]', raw):
                accepted, reason = False, 'quote_author_not_recipient'
            elif generic:
                accepted, reason = False, 'generic_phrase_or_family_role'
            elif entity.get('source') == 'visual_name_layout':
                # Image/text resemblance is not a semantic confirmation that
                # the words are a name. Keep the literal OCR candidate for
                # review, but never make it the only reason for personalized.
                accepted, reason = False, 'unverified_name_layout'
                review.append('Bố cục giống tên nhưng NER chưa xác nhận; cần kiểm tra tên từ nội dung OCR')
            elif (entity.get('source') in {'context_ner', 'visual_name_layout'}
                  and any(word in GENERIC_NAME_WORDS for word in words if word not in {'and', 'de', 'van', 'von'})):
                accepted, reason = False, 'ordinary_words_from_name_probe'
            elif (entity.get('source') == 'context_ner'
                  and text_words(raw) != words and len(text_words(raw)) > 3 and not self_identification):
                accepted, reason = False, 'name_probe_inside_ordinary_sentence'
            elif tiny_background:
                accepted, reason = False, 'small_background_label_not_recipient'
            elif global_scores.get('sticker_pattern', -1.) > name_score + .005 and area < .01:
                accepted, reason = False, 'decorative_sticker_reference'
            elif entity['score'] < minimum_score and not (entity.get('source') != 'gliner' and entity['score'] >= .70 and margin >= cfg.name_context_margin):
                accepted, reason = False, 'uncertain_name_entity'
                review.append('Tên riêng có điểm NER thấp')
            elif effective_margin < (0 if self_identification or entity.get('source') == 'recipient_caption' else cfg.name_context_margin):
                accepted, reason = False, 'name_context_not_confirmed:' + negative_kind
                if margin > -cfg.name_context_margin:
                    review.append('Ngữ cảnh tên chưa rõ')
            else:
                accepted, reason = True, 'named_layout_with_literal_ocr' if entity.get('source') == 'visual_name_layout' else 'buyer_name_context'
                if entity.get('source') == 'recipient_caption':
                    reason = 'literal_recipient_dedication'
                if entity.get('source') == 'visual_name_layout':
                    review.append('Tên đọc từ OCR trong bố cục cá nhân hóa; NER chưa xác nhận, cần kiểm tra nội dung tên khi dùng')
            decisions.append({**entity, 'bbox': box, 'ocr_line': line['text'], 'accepted': accepted,
                              'reason': reason, 'context_margin': round(effective_margin, 5)})
    # Name-like layout with no reliable PER is reviewable, never an invented name.
    if not any(d['accepted'] for d in decisions) and margin >= cfg.name_context_margin and feature.get('ocr'):
        review.append('Thiết kế giống mẫu có tên nhưng chưa xác nhận được tên riêng')
    return decisions, signatures, review


def plausible_photo_cutout(global_scores, face_scores):
    """The same crop eligibility is used before AI inference and at decision time."""
    photo_margin = face_scores.get('human_photo', -1.) - max(
        (v for k,v in face_scores.items() if k != 'human_photo'), default=1.)
    composite = global_scores.get('photo_composite', -1.)
    blocked = max((global_scores.get(k, -1.) for k in FACE_EXCLUDED_CONTEXTS), default=-1.)
    return composite >= global_scores.get('private_photo', -1.) and composite-blocked >= .005 and photo_margin >= -.01


def face_decisions(feature, cfg):
    global_scores = feature.get('style_scores', {})
    blocked = max(FACE_EXCLUDED_CONTEXTS,
                  key=lambda k: global_scores.get(k, -1.))
    personal_score = max(global_scores.get('private_photo', -1.), global_scores.get('photo_composite', -1.))
    global_block = global_scores.get(blocked, -1.) > personal_score + cfg.photo_context_margin
    decisions, review = [], []
    for face in feature.get('faces', []):
        scores = face.get('style_scores', {})
        kind = max(scores, key=scores.get) if scores else 'other'
        rival = max((value for key, value in scores.items() if key != 'human_photo'), default=1.)
        photo_margin = scores.get('human_photo', -1.) - rival
        global_margin = personal_score - global_scores.get(blocked, -1.)
        ai = face.get('ai_probability')
        # Compressed real face cutouts can sit close to the painted-face prompt.
        # This exception requires a low forensic score and specific composite
        # context; a general family/portrait similarity cannot enable it.
        low_ai_cutout = (ai is not None and ai <= cfg.ai_max_for_real
                        and plausible_photo_cutout(global_scores, scores))
        accepted, reason = False, kind
        if kind == 'animal':
            reason = 'animal_face'
        elif kind in {'illustration', 'other'} and not (kind == 'illustration' and low_ai_cutout):
            reason = 'illustration_or_not_a_human_face'
        elif global_block:
            reason = 'excluded_design_context:' + blocked
        else:
            strong_personal_context = global_margin >= cfg.photo_context_margin and photo_margin >= cfg.photo_context_margin
            if global_margin < cfg.photo_context_margin and not low_ai_cutout:
                reason = 'uncertain_private_vs_stock_context'
                review.append('Chưa phân biệt chắc chắn ảnh riêng với chân dung/mẫu có sẵn')
            elif photo_margin < cfg.photo_context_margin and not low_ai_cutout:
                reason = 'uncertain_photo_style'
                review.append('Chưa rõ mặt là ảnh chụp hay minh họa')
            elif ai is None and not strong_personal_context:
                reason = 'ai_check_not_available'
                review.append('Mặt nhỏ: chưa đủ ngữ cảnh ảnh cá nhân để xác nhận')
            elif (ai is not None and ai >= cfg.ai_min_for_fake
                  and not (ai < .95 and global_margin >= .06 and photo_margin >= .025)):
                reason = 'likely_ai_face'
                review.append('Điểm AI cao; không dùng mặt này làm bằng chứng cá nhân hóa')
            elif (ai is not None and ai > cfg.ai_max_for_real
                  and not (global_margin >= .04 and photo_margin >= .02)):
                reason = 'uncertain_ai_score'
                review.append('Điểm AI nằm trong vùng chưa chắc chắn')
            else:
                accepted = True
                reason = 'personal_photo_or_photo_composite' if strong_personal_context else 'photographic_human_face_passed_filters'
                if ai is None:
                    review.append('Mặt ảnh chụp nhỏ; kết luận dựa trên mặt và ngữ cảnh ảnh cá nhân, không có điểm AI tin cậy')
                elif ai > cfg.ai_max_for_real:
                    review.append('Ảnh cá nhân/ảnh ghép có điểm AI cao; giữ lại theo bằng chứng mặt và ngữ cảnh ảnh, cần kiểm tra khi dùng')
        decisions.append({**face, 'accepted': accepted, 'reason': reason})
    return decisions, review


def body_scan_candidate(scores, cfg):
    positive = max(scores.get('printed_body', -1.), scores.get('body_photo', -1.))
    negative = max(scores.get('wearer', -1.), scores.get('art_body', -1.), scores.get('other', -1.))
    return bool(scores) and positive - negative >= cfg.body_gate_margin


def body_decisions(feature, cfg):
    """Company review label, not a claim of buyer customization or sale legality.

    Detector evidence alone never promotes a wearer, artwork or skin-like object.
    These provisional margins require evaluation on company body/mocking photos.
    """
    if not cfg.body_enabled:
        return [], []
    global_scores = feature.get('body_style_scores', {})
    decisions, notes = [], []
    for body in feature.get('bodies', []):
        accepted, reason = False, 'unsupported_body_class'
        if body.get('class') not in BODY_TARGET_CLASSES:
            decisions.append({**body, 'accepted': False, 'reason': reason})
            continue
        box = body.get('bbox', [])
        if (len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
                or not 0 <= box[0] < box[2] <= 1000 or not 0 <= box[1] < box[3] <= 1000):
            decisions.append({**body, 'accepted': False, 'reason': 'invalid_body_box'})
            continue
        score = body.get('det_score', 0.)
        area = (box[2]-box[0]) * (box[3]-box[1]) / 1_000_000
        crop = body.get('style_scores', {})
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            reason = 'invalid_body_score'
        elif score < cfg.body_min_score:
            reason = 'low_body_detector_score'
            notes.append('Ứng viên vùng cơ thể có điểm phát hiện thấp; cần kiểm tra nếu dùng thiết kế')
        elif area < cfg.body_min_area:
            reason = 'body_region_too_small'
            notes.append('Ứng viên vùng cơ thể quá nhỏ để kết luận; cần kiểm tra')
        elif not global_scores or not crop:
            reason = 'body_context_unavailable'
            notes.append('Có ứng viên vùng cơ thể nhưng thiếu ngữ cảnh; cần kiểm tra')
        else:
            positive = max(global_scores.get('printed_body', -1.), global_scores.get('body_photo', -1.))
            negative_kind = max(['wearer', 'art_body', 'other'], key=lambda k: global_scores.get(k, -1.))
            margin = positive - global_scores.get(negative_kind, -1.)
            crop_positive = max(crop.get('printed_body', -1.), crop.get('body_photo', -1.))
            crop_negative = max(crop.get('art_body', -1.), crop.get('other', -1.))
            if margin < cfg.body_context_margin:
                reason = 'body_context:' + negative_kind
                notes.append('Có vùng cơ thể nhưng chưa rõ thuộc hình in hay người mẫu/tranh; cần kiểm tra')
            elif crop_positive - crop_negative < cfg.body_context_margin:
                reason = 'body_crop_not_photographic'
                notes.append('Vùng cơ thể chưa đủ rõ dạng ảnh chụp; cần kiểm tra')
            else:
                accepted, reason = True, 'photographic_body_design_for_company_review'
                notes.append('Hình cơ thể dạng ảnh chụp: ' + body['class'] + '; xếp personalized để kiểm tra trước đăng bán theo quy ước nội bộ')
        decisions.append({**body, 'accepted': accepted, 'reason': reason})
    return decisions, list(dict.fromkeys(notes))


def classify_features(feature, cfg):
    if feature.get('status') != 'ok':
        return {'status': feature.get('status', 'model_error'), 'predicted_label': '',
                'needs_review': 'yes', 'note': feature.get('note', 'Không đọc được ảnh bằng model')}
    names, signatures, name_review = name_decisions(feature, cfg)
    faces, face_review = face_decisions(feature, cfg)
    bodies, body_review = body_decisions(feature, cfg)
    eligible_names = list(dict.fromkeys(name['text'] for name in names if name['accepted']))
    eligible_faces = [face for face in faces if face['accepted']]
    eligible_bodies = [body for body in bodies if body['accepted']]
    notes = list(dict.fromkeys(name_review + face_review + body_review))
    if feature.get('ocr_boxes_truncated'):
        notes.append('Số vùng OCR vượt giới hạn, chưa đọc hết vùng chữ')
    if feature.get('face_crops_truncated'):
        notes.append('Số mặt vượt giới hạn phân loại, chưa xét hết mặt')
    if feature.get('body_crops_truncated'):
        notes.append('Số vùng cơ thể vượt giới hạn, chưa xét hết vùng')
    if feature.get('ner_skipped_long_lines'):
        notes.append('Có dòng OCR dài chưa được phân tích tên riêng')
    full_text = '\n'.join(line['text'] for line in feature.get('ocr', []))
    reasons = []
    if eligible_names:
        reasons.append('Tên cá nhân hóa: ' + ', '.join(eligible_names))
    if eligible_faces:
        reasons.append(f'{len(eligible_faces)} mặt ảnh chụp vượt các bộ lọc')
    if eligible_bodies:
        reasons.append('Cơ thể trong thiết kế, cần kiểm tra: ' + ', '.join(dict.fromkeys(b['class'] for b in eligible_bodies)))
    if not reasons:
        reasons.append('Chưa có tên, mặt hoặc hình cơ thể đủ điều kiện')
    rejected_names = list(dict.fromkeys(name['reason'] for name in names if not name['accepted']))
    rejected_faces = list(dict.fromkeys(face['reason'] for face in faces if not face['accepted']))
    if signatures:
        reasons.append('Loại chữ ký/copyright')
    if rejected_names:
        reasons.append('Tên bị loại: ' + ', '.join(rejected_names[:4]))
    if rejected_faces:
        reasons.append('Mặt bị loại: ' + ', '.join(rejected_faces[:4]))
    rejected_bodies = list(dict.fromkeys(body['reason'] for body in bodies if not body['accepted']))
    if rejected_bodies:
        reasons.append('Vùng cơ thể bị loại: ' + ', '.join(rejected_bodies[:4]))
    return {
        'status': 'ok', 'predicted_label': 'personalized' if eligible_names or eligible_faces or eligible_bodies else 'fixed',
        'text_detected': 'yes' if feature.get('ocr') else 'no',
        'face_candidate_detected': 'yes' if feature.get('faces') else 'no',
        'human_face_detected': 'yes' if eligible_faces else 'no',
        'human_body_detected': 'yes' if eligible_bodies else 'no',
        'body_candidate_detected': 'yes' if feature.get('bodies') else 'no',
        'personal_name_detected': 'yes' if names else 'no',
        'eligible_name_detected': 'yes' if eligible_names else 'no',
        'eligible_photo_detected': 'yes' if eligible_faces else 'no',
        'signature_detected': 'yes' if signatures else 'no',
        'ai_face_detected': 'yes' if any(f.get('ai_probability', -1) >= cfg.ai_min_for_fake for f in faces) else 'no',
        'ai_faces_evaluated': sum('ai_probability' in f for f in faces),
        'religious_art_detected': 'yes' if feature.get('style_scores') and max(feature['style_scores'], key=feature['style_scores'].get) == 'religious_art' else 'no',
        'detected_text': full_text[:cfg.ocr_text_chars], 'text_truncated': 'yes' if len(full_text) > cfg.ocr_text_chars else 'no',
        'detected_names': names, 'eligible_names': eligible_names, 'faces': faces, 'bodies': bodies, 'signatures': signatures,
        'human_face_count': len(eligible_faces), 'decision_reason': ' | '.join(reasons),
        'style_scores': feature.get('style_scores', {}),
        'needs_review': 'yes' if notes else 'no', 'note': ' | '.join(notes),
        'ocr_seconds': feature.get('cpu_seconds', 0),
        'model_seconds_allocated': feature.get('model_seconds_allocated', 0),
    }


# %% Neutral raw bounding boxes; never imply that every saved image is personalized
def draw_raw_boxes(image, feature, destination):
    boxes = [('TEXT', item['bbox'], '#1d4ed8') for item in feature.get('ocr', [])]
    boxes += [('FACE', item['bbox'], '#d97706') for item in feature.get('faces', [])]
    boxes += [('BODY', item['bbox'], '#be185d') for item in feature.get('bodies', [])]
    if not boxes:
        return 0
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    width = max(2, round(max(preview.size) / 350))
    for index, (label, box, color) in enumerate(boxes, 1):
        x1, y1, x2, y2 = [box[0] * preview.width / 1000, box[1] * preview.height / 1000,
                           box[2] * preview.width / 1000, box[3] * preview.height / 1000]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        draw.text((x1 + 2, max(0, y1 - 12)), f'{label} {index}', fill=color)
    destination = Path(destination)
    temporary = destination.with_name(destination.name + '.' + uuid.uuid4().hex + '.tmp')
    preview.save(temporary, format='JPEG', quality=90)
    os.replace(temporary, destination)
    return len(boxes)


# %% Product/image CSV export, keeping unreadable and unprocessed rows explicit
SIGNAL_COLUMNS = ['text_detected', 'face_candidate_detected', 'human_face_detected',
    'personal_name_detected', 'eligible_name_detected', 'eligible_photo_detected',
    'signature_detected', 'ai_face_detected', 'religious_art_detected']


def summarize_product(row, results, selected=True, ocr_text_chars=100):
    base = {k: v for k, v in row.items() if not k.startswith('_')}
    if not selected:
        return {**base, 'predicted_label': '', 'processing_status': 'not_selected', 'needs_review': 'yes'}
    pairs = row['_images']
    available = [(source, results[url]) for source, url in pairs if url in results]
    good = [result for _, result in available if result['status'] == 'ok']
    failed = [result for _, result in available if result['status'] != 'ok']
    pending = sum(url not in results for _, url in pairs)
    notes = [row.get('cleaning_note', '')]
    notes += [result.get('note', '') for _, result in available]
    if not pairs:
        notes.append('Không đọc được ảnh: thiếu URL hợp lệ')
    signals = {key: ('yes' if any(r.get(key) == 'yes' for r in good) else 'no') if good else '' for key in SIGNAL_COLUMNS}
    if good:
        label = 'personalized' if any(r.get('predicted_label') == 'personalized' for r in good) else 'fixed'
        status = 'partial' if failed else 'ok'
    else:
        label, status = '', 'no_valid_image'
    if pending:
        status = 'processing' if available else 'not_processed'
        if label != 'personalized':
            label = ''
        signals = {key: value if value == 'yes' else '' for key, value in signals.items()}
        notes.append(f'Còn {pending} URL chưa xử lý')
    names = list(dict.fromkeys(name for result in good for name in result.get('eligible_names', [])))
    detected_names = list(dict.fromkeys(name['text'] for result in good for name in result.get('detected_names', [])))
    paths = list(dict.fromkeys(r.get('annotated_image_path', '') for r in good if r.get('annotated_image_path')))
    texts = list(dict.fromkeys(r.get('detected_text', '') for r in good if r.get('detected_text')))
    joined_text = '\n\n'.join(texts)
    return {**base, **signals, 'predicted_label': label, 'processing_status': status,
        'images_attempted': len(available), 'images_ok': len(good), 'images_failed': len(failed),
        'images_pending': pending, 'detected_text': joined_text[:ocr_text_chars],
        'text_truncated': 'yes' if len(joined_text) > ocr_text_chars or any(r.get('text_truncated') == 'yes' for r in good) else 'no',
        'eligible_names': json_text(names),
        'detected_names': json_text(detected_names),
        'human_face_count': sum(r.get('human_face_count', 0) for r in good) if good else '',
        'annotated_image_paths': json_text(paths),
        'needs_review': 'yes' if failed or pending or not good or any(r.get('needs_review') == 'yes' for r in good) else 'no',
        'decision_reason': ' | '.join(dict.fromkeys(r.get('decision_reason', '') for r in good)),
        'note': ' | '.join(dict.fromkeys(v for v in notes if v)),
    }


def product_export_view(product_results, products):
    """Public CSV: original input columns plus the requested eleven predictions.

    Internal IDs/status fields remain available to benchmark, resume and diagnostics.
    """
    source_columns = products.attrs.get('source_columns')
    if source_columns is None:
        raise ValueError('Thiếu thông tin cột gốc; cần tạo products bằng clean_products().')
    source = products.loc[:, source_columns].copy().reset_index(drop=True)
    source = source.rename(columns=products.attrs['source_column_labels'])
    aligned = product_results.set_index('source_row_id').reindex(products.source_row_id)
    predictions = aligned.reindex(columns=PUBLIC_PRODUCT_COLUMNS, fill_value='').fillna('').copy()
    # Without a public status column, keep otherwise unexplained blank labels clear.
    status_notes = {
        'not_selected': 'Ngoài phạm vi được chọn cho lần chạy này',
        'not_processed': 'Chưa xử lý ảnh trong lần chạy này',
        'processing': 'Chưa xử lý hết ảnh của sản phẩm',
        'no_valid_image': 'Không có ảnh hợp lệ để phân loại',
    }
    missing_note = predictions['note'].eq('')
    predictions.loc[missing_note, 'note'] = aligned.loc[missing_note, 'processing_status'].map(status_notes).fillna('')
    return pd.concat([source, predictions.reset_index(drop=True)], axis=1)


def export_results(ctx, products, selected, results):
    selected_ids = set(selected.source_row_id)
    product_rows, image_rows = [], []
    for row in products.to_dict('records'):
        product_rows.append(summarize_product(row, results, row['source_row_id'] in selected_ids, ctx.cfg.ocr_text_chars))
        if row['source_row_id'] not in selected_ids:
            continue
        for source, url in row['_images']:
            if url not in results:
                continue
            result = results[url]
            flat = {key: json_text(value) if isinstance(value, (dict, list)) else value for key, value in result.items()}
            image_rows.append({'source_row_id': row['source_row_id'], 'provider': row['provider'],
                              'title': row['title'], 'image_source': source, **flat})
    product_output = pd.DataFrame(product_rows).fillna('')
    for key in ['predicted_label', 'processing_status', 'needs_review', *SIGNAL_COLUMNS]:
        if key not in product_output:
            product_output[key] = ''
    image_output = pd.DataFrame(image_rows)
    if image_output.empty:
        image_output = pd.DataFrame(columns=['source_row_id', 'provider', 'title', 'image_source', 'image_url', 'status'])
    product_output['pipeline_version'] = ctx.cfg.version
    atomic_csv(product_export_view(product_output, products), ctx.run_dir / 'product_predictions.csv')
    atomic_csv(image_output, ctx.run_dir / 'image_predictions.csv')
    return product_output, image_output


# %% Bounded parallel scheduler: I/O before models, deduplicate content, no retry
class Pipeline:
    def __init__(self, ctx, workers):
        if not workers:
            raise ValueError('Cần ít nhất một model worker')
        self.ctx, self.cfg, self.workers = ctx, ctx.cfg, workers
        self.store = ImageStore(ctx)
        self.executors = [ThreadPoolExecutor(max_workers=1) for _ in workers]
        self.results, self.workload = {}, {}
        self.stats = Counter()
        self.started = time.monotonic()
        ctx.started = self.started  # Model setup is excluded; data I/O is included.
        self.job_status = 'initialized'

    def close(self):
        for executor in self.executors:
            executor.shutdown(wait=True, cancel_futures=True)

    def annotation_link(self, key):
        source = self.ctx.box_dir / f'{key}.jpg'
        if not source.is_file():
            return ''
        destination = self.ctx.run_dir / 'annotated_images' / source.name
        if not destination.exists():
            try:
                os.link(source, destination)
            except OSError:
                shutil.copyfile(source, destination)
        return destination.relative_to(self.ctx.run_dir).as_posix()

    def publish(self, prepared, feature, source):
        result = {**classify_features(feature, self.cfg), 'image_url': prepared['image_url'],
            'content_key': prepared['content_key'], 'inference_source': source,
            'download_source': prepared.get('source', ''), 'download_seconds': prepared.get('download_seconds', 0),
            'annotated_image_path': self.annotation_link(prepared['content_key']),
            'worker': feature.get('worker', ''), 'feature_signature': self.ctx.feature_signature,
            'policy_signature': self.ctx.policy_signature}
        self.record(result)

    def record(self, result):
        url = result['image_url']
        if url in self.results:
            return
        result.setdefault('feature_signature', self.ctx.feature_signature)
        result.setdefault('policy_signature', self.ctx.policy_signature)
        self.results[url] = result
        key = hashlib.sha256(url.encode()).hexdigest()
        atomic_json(self.ctx.run_dir / 'image_results' / (key + '.json'), result)
        self.stats['urls_completed'] += 1
        self.stats['url_' + result['status']] += 1
        elapsed = time.monotonic() - self.started
        done = len(self.results)
        total = len(self.workload)
        eta = elapsed / done * (total - done) if done else None
        self.ctx.log(f"[IMAGE_DONE] done={done}/{total} input={self.workload[url]} status={result['status']} "
            f"label={result.get('predicted_label', '-')} source={result.get('inference_source', '-')} "
            f"elapsed_min={elapsed / 60:.1f} eta_min={eta / 60:.1f}",
            completed_images=done, total_images=total, elapsed_seconds=round(elapsed, 3),
            estimated_remaining_seconds=round(eta, 3), job_status=self.job_status)

    def cleanup_prepared(self, key):
        if not self.cfg.keep_prepared_images:
            (self.ctx.prepared_dir / f'{key}.png').unlink(missing_ok=True)

    def run_urls(self, urls, stage, checkpoint=None):
        urls = list(dict.fromkeys(urls))
        for url in urls:
            self.workload.setdefault(url, len(self.workload) + 1)
        todo = deque(url for url in urls if url not in self.results)
        pending, groups, ready, busy = {}, {}, deque(), set()
        io_pool = ThreadPoolExecutor(max_workers=self.cfg.download_workers)
        stage_started = time.monotonic()
        before = self.stats.copy()
        last_checkpoint, last_count = stage_started, len(self.results)
        ready_since = None
        expired_logged = False
        self.job_status = stage.lower()

        def save_checkpoint(force=False):
            nonlocal last_checkpoint, last_count
            now = time.monotonic()
            if force or len(self.results) - last_count >= self.cfg.checkpoint_images or now - last_checkpoint >= self.cfg.checkpoint_seconds:
                if checkpoint is not None:
                    checkpoint(self.results)
                atomic_json(self.ctx.run_dir / 'runtime_stats.json', dict(self.stats))
                last_checkpoint, last_count = now, len(self.results)

        def dispatch():
            nonlocal ready_since
            if self.ctx.expired():
                return
            for index, worker in enumerate(self.workers):
                if index in busy or not ready:
                    continue
                if len(ready) < self.cfg.batch_size and (todo or any(k == 'io' for k, _ in pending.values())) and time.monotonic() - ready_since < .2:
                    continue
                batch = [ready.popleft() for _ in range(min(self.cfg.batch_size, len(ready)))]
                if not ready:
                    ready_since = None
                future = self.executors[index].submit(worker.process, batch)
                pending[future] = ('model', (index, {item['content_key'] for item in batch}))
                busy.add(index)
                self.ctx.log(f'[MODEL_START] stage={stage} worker={index} batch={len(batch)}')

        self.ctx.log(f'[{stage}_START] urls={len(urls)} pending={len(todo)} workers={len(self.workers)}')
        try:
            while todo or pending or ready:
                if self.ctx.expired():
                    if not expired_logged:
                        self.ctx.log('[TIME_BUDGET] Dừng nhận ảnh mới; giữ CSV còn not_processed để resume')
                        expired_logged = True
                        self.job_status = 'time_budget_reached'
                    todo.clear()
                    ready.clear()
                    for future, (kind, _) in pending.items():
                        if kind == 'io':
                            future.cancel()
                while todo and len(pending) < self.cfg.prefetch_images and len(ready) < self.cfg.prefetch_images:
                    url = todo.popleft()
                    pending[io_pool.submit(self.store.prepare, url)] = ('io', url)
                dispatch()
                if not pending:
                    break
                done, _ = wait(pending, timeout=.2 if ready else 1, return_when=FIRST_COMPLETED)
                for future in done:
                    kind, value = pending.pop(future)
                    if future.cancelled():
                        continue
                    if kind == 'io':
                        prepared = future.result()
                        self.stats['source_' + prepared.get('source', 'unknown')] += 1
                        if prepared['status'] == 'download_error':
                            self.record({**prepared, 'predicted_label': '', 'needs_review': 'yes',
                                         'inference_source': 'skipped_before_models'})
                            continue
                        key = prepared['content_key']
                        cached = self.ctx.cached_feature(key)
                        if cached is not None:
                            self.stats['content_cache_hits'] += 1
                            self.publish(prepared, cached, 'feature_cache')
                            self.cleanup_prepared(key)
                        elif self.ctx.expired():
                            continue  # Prepared PNG remains cached for the next run.
                        elif key in groups:
                            groups[key].append(prepared)
                            self.stats['content_duplicates'] += 1
                        else:
                            groups[key] = [prepared]
                            if not ready:
                                ready_since = time.monotonic()
                            ready.append(prepared)
                    else:
                        index, expected = value
                        features = future.result()  # Systemic model failure stops, never retries the batch.
                        if {f['content_key'] for f in features} != expected or len(features) != len(expected):
                            raise RuntimeError('Worker không trả đúng một kết quả cho mỗi nội dung ảnh')
                        busy.remove(index)
                        dispatch()  # Overlap next model batch with annotation/cache/CSV work.
                        for feature in features:
                            key = feature['content_key']
                            feature['feature_signature'] = self.ctx.feature_signature
                            atomic_json(self.ctx.feature_path(key), feature)
                            self.stats['new_contents'] += 1
                            self.stats['new_' + feature['status']] += 1
                            self.stats['model_seconds_allocated'] += feature.get('model_seconds_allocated', 0)
                            for prepared in groups.pop(key):
                                self.publish(prepared, feature, 'new_inference')
                            self.cleanup_prepared(key)
                        self.ctx.log(f'[MODEL_DONE] stage={stage} worker={index}')
                save_checkpoint()
        except Exception as error:
            self.job_status = 'model_or_pipeline_failure'
            atomic_json(self.ctx.run_dir / 'fatal_error.json', {'type': type(error).__name__, 'message': str(error)[:2000]})
            self.ctx.log(f'[FATAL] {type(error).__name__}: {str(error)[:400]}')
            raise
        finally:
            for future, (kind, _) in pending.items():
                if kind == 'io':
                    future.cancel()
            io_pool.shutdown(wait=True, cancel_futures=True)
            save_checkpoint(force=True)
        elapsed = time.monotonic() - stage_started
        return {'stage': stage, 'urls_in_stage': len(urls), 'stage_seconds': round(elapsed, 3),
            'resolved_urls': sum(url in self.results for url in urls),
            'stats_delta': dict(self.stats - before), 'job_status': self.job_status}


# %% Stratified benchmark and optional manual-label evaluation
def benchmark_subset(selected, cfg, dataset_sha):
    rng = random.Random(42)
    required = set(selected.source_row_id) & REGRESSION_FIXED_IDS if dataset_sha == KNOWN_DATASET_SHA else set()
    ids = list(sorted(required))
    queues = []
    for _, group in selected.groupby('provider', sort=False):
        values = [int(v) for v in group.source_row_id if int(v) not in required]
        rng.shuffle(values)
        queues.append(deque(values))
    while len(ids) < min(len(selected), cfg.benchmark_products) and any(queues):
        for queue in queues:
            if queue and len(ids) < min(len(selected), cfg.benchmark_products):
                ids.append(queue.popleft())
    return selected[selected.source_row_id.isin(ids)]


def evaluate_outputs(product_output, ctx):
    report = {'accuracy_verified': False}
    if ctx.dataset_sha == KNOWN_DATASET_SHA:
        tested = product_output[product_output.source_row_id.isin(REGRESSION_FIXED_IDS)]
        report['regression_fixed_evaluated'] = int(tested.predicted_label.isin(['fixed', 'personalized']).sum())
        report['regression_fixed_unavailable'] = tested.loc[~tested.predicted_label.isin(['fixed', 'personalized']), 'source_row_id'].tolist()
        report['regression_false_positive_ids'] = tested.loc[tested.predicted_label == 'personalized', 'source_row_id'].tolist()
    if ctx.cfg.gold_labels_csv:
        gold = pd.read_csv(ctx.cfg.gold_labels_csv, dtype=str, keep_default_na=False)
        label_column = 'label' if 'label' in gold else 'predicted_label'
        if 'source_row_id' not in gold or label_column not in gold:
            raise ValueError('Gold CSV cần source_row_id,label')
        ids = parse_row_ids(gold.source_row_id)
        if len(ids) != len(gold) or not set(gold[label_column]) <= {'fixed', 'personalized'}:
            raise ValueError('Gold CSV trùng ID hoặc nhãn không hợp lệ')
        gold['source_row_id'] = gold.source_row_id.astype(int)
        gold = gold.rename(columns={label_column: 'gold_label'})
        merged = product_output[['source_row_id', 'predicted_label']].merge(gold[['source_row_id', 'gold_label']], on='source_row_id')
        evaluated = merged[merged.predicted_label.isin(['fixed', 'personalized'])]
        tp = int(((evaluated.gold_label == 'personalized') & (evaluated.predicted_label == 'personalized')).sum())
        fp = int(((evaluated.gold_label == 'fixed') & (evaluated.predicted_label == 'personalized')).sum())
        fn = int(((evaluated.gold_label == 'personalized') & (evaluated.predicted_label == 'fixed')).sum())
        report.update(gold_evaluated=len(evaluated), gold_unavailable=len(merged) - len(evaluated),
            true_positive=tp, false_positive=fp, false_negative=fn,
            precision_personalized=tp / (tp + fp) if tp + fp else None,
            recall_personalized=tp / (tp + fn) if tp + fn else None,
            gold_metrics_available=bool(len(evaluated)),
            gold_outside_evaluated_scope=len(gold) - len(merged))
    return report


def run_workflow(ctx, products, selected, pipeline):
    all_urls = list(dict.fromkeys(url for row in selected.to_dict('records') for _, url in row['_images']))
    for url in all_urls:
        pipeline.workload.setdefault(url, len(pipeline.workload) + 1)
        cached = read_json(ctx.run_dir / 'image_results' / (hashlib.sha256(url.encode()).hexdigest() + '.json'))
        if (cached and cached.get('image_url') == url
                and cached.get('feature_signature') == ctx.feature_signature
                and cached.get('policy_signature') == ctx.policy_signature):
            pipeline.results[url] = cached
            pipeline.stats['resumed_decision_urls'] += 1
    if pipeline.results:
        ctx.log(f'[RESUME] cached_decisions={len(pipeline.results)}/{len(all_urls)}; unreadable URLs remain skipped')
    sample = benchmark_subset(selected, ctx.cfg, ctx.dataset_sha)
    sample_urls = list(dict.fromkeys(url for row in sample.to_dict('records') for _, url in row['_images']))
    checkpoint = lambda results: export_results(ctx, products, selected, results)
    try:
        benchmark = pipeline.run_urls(sample_urls, 'BENCHMARK', checkpoint)
        product_output, image_output = checkpoint(pipeline.results)
        evaluation = evaluate_outputs(product_output[product_output.source_row_id.isin(sample.source_row_id)], ctx)
        benchmark['quality'] = evaluation
        delta = benchmark['stats_delta']
        new_contents = delta.get('new_contents', 0)
        model_errors = delta.get('new_model_error', 0)
        new_url_count = delta.get('source_download', 0)
        benchmark['model_error_rate'] = model_errors / new_contents if new_contents else None
        benchmark['urls_per_second_end_to_end'] = len(sample_urls) / max(.001, benchmark['stage_seconds'])
        benchmark['successful_new_contents_per_second'] = delta.get('new_ok', 0) / max(.001, benchmark['stage_seconds'])
        fresh_sample = len(sample_urls) >= 8 and new_url_count >= len(sample_urls) * .5
        remaining = len(all_urls) - len(pipeline.results)
        benchmark['estimated_remaining_minutes'] = remaining * benchmark['stage_seconds'] / max(1, len(sample_urls)) / 60 if fresh_sample else None
        benchmark['ETA_is_empirical_and_not_accuracy'] = True
        benchmark['fresh_sample_for_ETA'] = fresh_sample
        atomic_json(ctx.run_dir / 'benchmark.json', benchmark)
        ctx.log('[BENCHMARK_RESULT] ' + json_text(benchmark))
        blockers = []
        if new_contents >= 8 and model_errors / new_contents > ctx.cfg.max_model_error_rate:
            blockers.append('model_error_rate_high')
        if ctx.cfg.stop_on_regression_failure and evaluation.get('regression_false_positive_ids'):
            blockers.append('known_fixed_regression_failed')
        estimate = benchmark['estimated_remaining_minutes']
        if estimate is not None and ctx.cfg.max_estimated_full_minutes is not None and estimate > ctx.cfg.max_estimated_full_minutes:
            blockers.append('ETA_exceeds_configured_budget')
        if ctx.cfg.mode == 'full' and not blockers and not ctx.expired():
            pipeline.run_urls(all_urls, 'FULL', checkpoint)
            pipeline.job_status = 'time_budget_reached' if ctx.expired() else 'completed'
        elif ctx.cfg.mode == 'benchmark':
            pipeline.job_status = 'time_budget_reached' if ctx.expired() else 'benchmark_completed'
        else:
            pipeline.job_status = 'stopped_after_benchmark'
            ctx.log('[FULL_NOT_STARTED] ' + ', '.join(blockers or ['time_budget_reached']))
    finally:
        product_output, image_output = checkpoint(pipeline.results)
        atomic_json(ctx.run_dir / 'runtime_stats.json', dict(pipeline.stats))
        atomic_json(ctx.run_dir / 'completion.json', {
            'job_status': pipeline.job_status, 'urls_completed': len(pipeline.results), 'urls_total': len(all_urls),
            'all_requested_urls_completed': len(pipeline.results) == len(all_urls),
            'elapsed_data_processing_seconds': round(time.monotonic() - pipeline.started, 3),
            'selected_products': len(selected), 'mode': ctx.cfg.mode,
        })
        pipeline.close()
    return product_output, image_output


# %% Package only reviewable outputs, never temporary PNGs or model weights
def create_result_zip(ctx):
    import zipfile
    destination = ctx.root / (ctx.run_dir.name + '_results.zip')
    temporary = destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(ctx.run_dir.rglob('*')):
            if path.is_file() and not path.name.endswith('.tmp'):
                archive.write(path, arcname=(Path(ctx.run_dir.name) / path.relative_to(ctx.run_dir)).as_posix())
    os.replace(temporary, destination)
    return destination
