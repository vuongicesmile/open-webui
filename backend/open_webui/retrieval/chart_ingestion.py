import asyncio
import json
import logging
import os
import re
import weakref
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import httpx
from langchain_core.documents import Document
from open_webui.retrieval.table_chunks import markdown_tables, native_table

log = logging.getLogger(__name__)

# Đầu vào là cấu hình backend. Cờ tắt giữ đường upload hiện có cho mọi loader.
ENABLED = os.environ.get('CHART_ENRICHMENT_ENABLED', 'false').lower() == 'true'


# Cùng mẫu khóa theo tài nguyên của Open WebUI. Thu hồi khóa khi request cuối cùng kết thúc.
_file_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
_upload_slots = asyncio.Semaphore(2)


def file_lock(file_id):
    return _file_locks.setdefault(file_id, asyncio.Lock())


class StructuredChunk(Document):
    """Chunk được adapter tạo sau kiểm quyền, giữ nguyên các hàng khi đi qua splitter."""


class StructuredBlock(Document):
    # Một bản Markdown đầy đủ để tóm tắt, nhiều phần tự chứa ngữ cảnh để embedding.
    chunks: list[str]


def for_index(pieces):
    docs = []
    for piece in pieces:
        if isinstance(piece, StructuredBlock):
            # Tách metadata bảng và chart để truy vấn/Knowledge phân biệt nguồn của hàng.
            kind = piece.metadata['content_type']
            for part, content in enumerate(piece.chunks):
                docs.append(
                    StructuredChunk(
                        page_content=content,
                        metadata={**piece.metadata, f'{kind}_part': part, f'{kind}_parts': len(piece.chunks)},
                    )
                )
        else:
            docs.append(piece)
    return docs


def markdown_blocks(docs, budget):
    # Chạy trên text của từng document trước splitter; chart và bảng PDF native đã đóng gói.
    for doc in docs:
        if isinstance(doc, (StructuredChunk, StructuredBlock)) or '|' not in doc.page_content:
            yield doc
            continue
        start = 0
        for left, right, parts, meta in markdown_tables(doc.page_content, budget):
            if left > start:
                yield Document(page_content=doc.page_content[start:left], metadata=doc.metadata)
            yield StructuredBlock(
                page_content=doc.page_content[left:right], chunks=parts, metadata={**doc.metadata, **meta}
            )
            start = right
        if start < len(doc.page_content):
            yield Document(page_content=doc.page_content[start:], metadata=doc.metadata) if start else doc


def enrich_markdown(file_id, docs, original_content, budget):
    pieces = list(markdown_blocks(docs, budget))
    if not any(isinstance(piece, StructuredBlock) for piece in pieces):
        return docs, original_content, None
    content, manifest = pack(
        pieces,
        {
            'file_id': file_id,
            'version': 'markdown-tables.1',
            'complete': True,
            'warnings': [],
            'charts': [],
        },
    )
    return for_index(pieces), content, manifest


def _position(text, block, previous, following):
    # Dò mốc trong chính chữ của loader: caption duy nhất, sau đó các dòng lân cận theo
    # thứ tự block PDF. Không sắp lại cột, không xóa chữ khi bbox của chữ đè lên chart.
    caption = block['metadata'].get('caption')
    anchors = []
    if caption:
        after = any(caption in b['content'] for b in previous[:1])
        anchors.append((caption, after))
    for neighbors, after in ((following, False), (previous, True)):
        for neighbor in neighbors[:3]:
            lines = neighbor['content'].strip().splitlines()
            if lines:
                anchors.append((lines[-1] if after else lines[0], after))
    for anchor, after in anchors:
        words = anchor.split()
        if not words:
            continue
        pattern = r'\s+'.join(map(re.escape, words))
        hits = list(re.finditer(pattern, text))
        if len(hits) == 1:
            return (hits[0].end() if after else hits[0].start()), None
    return len(text), 'No unique loader text anchor; attached at end of source page.'


def _chart_offsets(doc, blocks, warnings):
    charts = []
    for i, block in enumerate(blocks):
        if block['block_type'] != 'chart':
            continue
        before = [b for b in reversed(blocks[:i]) if b['block_type'] == 'text']
        after = [b for b in blocks[i + 1 :] if b['block_type'] == 'text']
        pos, warning = _position(doc.page_content, block, before, after)
        if warning:
            block['metadata']['ordering_warning'] = warning
        if block['metadata'].get('ordering_warning'):
            warnings.append(f'{block["block_id"]}: {block["metadata"]["ordering_warning"]}')
        charts.append((pos, block))
    return sorted(charts, key=lambda entry: entry[0])


def _page_entries(doc, blocks, tables, report, budget):
    entries = []
    for pos, block in _chart_offsets(doc, blocks, report['warnings']):
        entries.append(
            (
                pos,
                pos,
                StructuredBlock(
                    page_content=block['content'],
                    chunks=block['chunks'],
                    metadata={**doc.metadata, **block['metadata'], 'page': block['page'] - 1},
                ),
            )
        )
    for table in tables:
        # Nguồn được backend gắn từ UUID đã kiểm quyền, cùng nguồn được lặp vào chunk.
        table = {**table, 'source_url': f'/api/v1/files/{report["file_id"]}/content#page={table["page"]}'}
        left, right, body, parts, meta = native_table(doc.page_content, table, budget)
        meta['source_url'] = f'/api/v1/files/{report["file_id"]}/content#page={table["page"]}'
        if 'ordering_warning' in meta:
            report['warnings'].append(f'{table["table_id"]}: {meta["ordering_warning"]}')
        entries.append(
            (left, right, StructuredBlock(page_content=body, chunks=parts, metadata={**doc.metadata, **meta}))
        )
    return sorted(entries, key=lambda e: (e[0], e[1]))


def merge_loader_pages(docs, report, budget):
    # Trang của PDFLoader đánh từ 0, nguồn MCP đánh từ 1. Mode single dùng dấu phân trang.
    by_page = defaultdict(list)
    for block in report['blocks']:
        by_page[block['page']].append(block)
    if len(docs) == 1 and 'page' not in docs[0].metadata:
        parts = docs[0].page_content.split('\f')
        if len(parts) == report['total_pages']:
            docs = [
                Document(page_content=part, metadata={**docs[0].metadata, 'page': i}) for i, part in enumerate(parts)
            ]
    pages = [doc.metadata.get('page') for doc in docs]
    if pages != list(range(report['total_pages'])):
        # Không xác định được trang từ loader tùy biến: vẫn giữ chart trong manifest
        # cho tóm tắt toàn file và giữ nguyên chữ để index. Báo rõ thiếu chart trong index.
        report['complete'] = False
        report['warnings'].append('Loader page mapping unavailable; charts retained in manifest only.')
        return docs

    tables = defaultdict(list)
    for table in report.get('tables', []):
        tables[table['page']].append(table)
    pieces = []
    for index, doc in enumerate(docs, start=1):
        entries = _page_entries(doc, by_page[index], tables[index], report, budget)
        # Chỉ tiêu thụ đoạn chữ của bảng đã khớp đủ; chart tại offset bên trong bảng vẫn giữ riêng.
        start = 0
        for left, right, piece in entries:
            if left > start:
                pieces.append(Document(page_content=doc.page_content[start:left], metadata=doc.metadata))
            pieces.append(piece)
            start = max(start, right)
        if start < len(doc.page_content) or not entries:
            pieces.append(Document(page_content=doc.page_content[start:], metadata=doc.metadata))
    # Thứ tự manifest khớp thứ tự đọc thực tế, kể cả hai hình ở hai cột.
    chart_positions = {
        p.metadata['chart_id']: i
        for i, p in enumerate(pieces)
        if isinstance(p, StructuredBlock) and p.metadata['content_type'] == 'chart'
    }
    report['charts'].sort(key=lambda item: chart_positions[item['chart_id']])
    return pieces


def pack(pieces, report):
    # Chỉ lưu offset, loại và metadata để tái tạo đúng chunk từ file.data.content, kể cả khi
    # collection tạm mất. File SQL và manifest dùng cùng vòng đời và cùng ACL.
    spans, offset = [], 0
    for doc in pieces:
        end = offset + len(doc.page_content)
        span = {
            'start': offset,
            'end': end,
            'chart': isinstance(doc, StructuredBlock) and doc.metadata['content_type'] == 'chart',
            'metadata': doc.metadata,
        }
        # Giữ marker chart cũ để restore được cả manifest tạo từ phiên bản trước.
        if isinstance(doc, StructuredBlock) and doc.metadata['content_type'] == 'table':
            span['table'] = True
        if isinstance(doc, StructuredBlock) and (len(doc.chunks) > 1 or doc.chunks[0] != doc.page_content):
            # Lưu ranh giới hàng đã chia; bản content đọc toàn file chỉ giữ một bảng.
            span['chunks'] = doc.chunks
        spans.append(span)
        offset = end + 2
    content = '\n\n'.join(doc.page_content for doc in pieces)
    return content, {**report, 'spans': spans}


def restore(file):
    # Chỉ nhận file đọc từ SQL sau kiểm quyền; bỏ qua các marker do client gửi trong file.meta.
    manifest = file.data['chart_manifest']
    content = file.data['content']
    pieces = []
    for span in manifest['spans']:
        body = content[span['start'] : span['end']]
        if span['chart'] or span.get('table'):
            pieces.append(
                StructuredBlock(page_content=body, metadata=span['metadata'], chunks=span.get('chunks', [body]))
            )
        else:
            pieces.append(Document(page_content=body, metadata=span['metadata']))
    return for_index(pieces)


def fingerprint(content, manifest):
    # Loại thời gian, cache và số lần OCR khỏi hash: cache nóng/lạnh phải cùng một index.
    # collection_name do backend thêm sau lần index đầu; chỉ lấy thuộc tính ảnh hưởng
    # nội dung/sắp xếp. Cùng file và cấu hình cho cùng hash dù metadata quản trị thay đổi.
    stable = {k: manifest[k] for k in ('version', 'complete', 'warnings')}
    stable['layout'] = [
        (
            s['start'],
            s['end'],
            s['chart'],
            s.get('chunks'),
            {
                k: s['metadata'][k]
                for k in (
                    'page',
                    'bbox',
                    'chart_id',
                    'chart_part',
                    'table_id',
                    'table_headers',
                    'header_page',
                    'extraction_status',
                    'ordering_warning',
                )
                if k in s['metadata']
            },
        )
        for s in manifest['spans']
    ]
    canonical = content + '\0' + json.dumps(stable, sort_keys=True, ensure_ascii=False, default=str)
    # Hai bản upload cùng tài liệu chỉ khác UUID trong liên kết nguồn vẫn phải kích hoạt
    # kiểm tra trùng nội dung của Knowledge. Link trong nội dung lưu trữ giữ nguyên UUID thật.
    return canonical.replace(f'- Source: /api/v1/files/{manifest["file_id"]}/content#page=', '- Source: PDF#page=')


async def enrich(file, path, docs, chunk_size):
    # Chỉ gửi tệp do Storage trả về sau khi index_file kiểm quyền. URL và khóa do admin đặt.
    try:
        base = os.environ['CHART_INGESTION_URL'].rstrip('/')
        key = os.environ['CHART_INGESTION_KEY']

        def read_limited():
            limit = int(os.getenv('CHART_MAX_PDF_BYTES', '25000000'))
            with Path(path).open('rb') as stream:
                content = stream.read(limit + 1)
            if len(content) > limit:
                raise ValueError('PDF exceeds configured size limit.')
            return content

        # Chặn cả lúc đọc file ở backend, trước khi sidecar nhận body.
        async with _upload_slots, httpx.AsyncClient(timeout=120, trust_env=False, follow_redirects=False) as client:
            response = await client.post(
                f'{base}/ingestion/v1/files/{file.id}',
                params={'chunk_size': chunk_size},
                content=await asyncio.to_thread(read_limited),
                headers={
                    'Authorization': f'Bearer {key}',
                    'Content-Type': 'application/pdf',
                    'X-PDF-Name': quote(file.filename, safe=''),
                },
            )
            response.raise_for_status()
            report = response.json()
        if report['file_id'] != file.id:
            raise ValueError('Source file mismatch.')
        pieces = merge_loader_pages(docs, report, chunk_size)
        del report['blocks']
    except Exception as error:
        # Lỗi dịch vụ/loader không làm hỏng upload. Chỉ ghi loại lỗi, không log PDF/token.
        reason = f'Chart enrichment unavailable ({type(error).__name__}).'
        log.warning(reason)
        report = {
            'file_id': file.id,
            'version': 'unavailable',
            'complete': False,
            'warnings': [reason],
            'charts': [],
            'processed_pages': 0,
        }
        pieces = docs
    pieces = list(markdown_blocks(pieces, chunk_size))
    content, manifest = pack(pieces, report)
    return for_index(pieces), content, manifest
