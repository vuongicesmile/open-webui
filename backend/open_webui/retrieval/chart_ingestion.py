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


# Đầu vào: UUID file đã xác thực ở caller. Đầu ra: khóa dùng chung cho index/delete trong process.
def file_lock(file_id):
    # Các request cùng UUID dùng cùng khóa; weak reference cho phép thu hồi khi không còn dùng.
    return _file_locks.setdefault(file_id, asyncio.Lock())


class StructuredChunk(Document):
    """Chunk được adapter tạo sau kiểm quyền, giữ nguyên các hàng khi đi qua splitter."""


class StructuredBlock(Document):
    # Một bản Markdown đầy đủ để tóm tắt, nhiều phần tự chứa ngữ cảnh để embedding.
    chunks: list[str]


# Đầu vào: Document/StructuredBlock theo thứ tự. Đầu ra: Document/StructuredChunk cho RAG.
# Ví dụ một bảng 20 hàng tạo nhiều chunk, mỗi chunk đã chứa header và context.
def for_index(pieces):
    # Tích lũy đầu vào embedding theo đúng thứ tự các block của tài liệu.
    docs = []
    # Duyệt thứ tự đã merge, không đưa toàn bộ bảng/chart xuống cuối file.
    for piece in pieces:
        # Chỉ block do adapter tạo mới được quyền bỏ qua generic splitter.
        if isinstance(piece, StructuredBlock):
            # Tách metadata bảng và chart để truy vấn/Knowledge phân biệt nguồn của hàng.
            kind = piece.metadata['content_type']
            # Gắn số phần 0-based để truy vết các nhóm hàng thuộc cùng bảng/chart.
            for part, content in enumerate(piece.chunks):
                docs.append(
                    StructuredChunk(
                        page_content=content,
                        metadata={**piece.metadata, f'{kind}_part': part, f'{kind}_parts': len(piece.chunks)},
                    )
                )
        else:
            # Giữ Document chữ thường để tiếp tục dùng cấu hình splitter hiện có.
            docs.append(piece)
    # Trả danh sách tương thích pipeline embedding hiện tại.
    return docs


# Đầu vào: documents loader và ngân sách ký tự. Đầu ra: iterator chữ thường + bảng nguyên khối.
def markdown_blocks(docs, budget):
    # Chạy trên text của từng document trước splitter; chart và bảng PDF native đã đóng gói.
    for doc in docs:
        # Bỏ qua block đã xử lý hoặc chắc chắn không có bảng Markdown để tránh tạo chunk trùng.
        if isinstance(doc, (StructuredChunk, StructuredBlock)) or '|' not in doc.page_content:
            # Giữ nguyên document và metadata khi không cần xử lý bảng.
            yield doc
            continue
        # Offset chữ chưa tiêu thụ trong trang/document hiện tại.
        start = 0
        # Detector trả phạm vi bảng, chunk theo hàng và metadata tên cột.
        for left, right, parts, meta in markdown_tables(doc.page_content, budget):
            # Phần chữ trước bảng vẫn cần được giữ để index và tóm tắt.
            if left > start:
                yield Document(page_content=doc.page_content[start:left], metadata=doc.metadata)
            # Đánh dấu bảng tin cậy do backend tạo để downstream giữ nguyên ranh giới hàng.
            yield StructuredBlock(
                page_content=doc.page_content[left:right], chunks=parts, metadata={**doc.metadata, **meta}
            )
            # Tiếp tục sau bảng vừa đóng gói, tránh index lại chính bảng dưới dạng chữ phẳng.
            start = right
        # Giữ đoạn văn còn lại sau bảng cuối cùng.
        if start < len(doc.page_content):
            yield Document(page_content=doc.page_content[start:], metadata=doc.metadata) if start else doc


# Đầu vào: UUID, chữ loader, toàn văn gốc và ngân sách. Đầu ra: docs, content, manifest hoặc None.
def enrich_markdown(file_id, docs, original_content, budget):
    # Chuyển bảng Markdown thành block trước khi đóng gói manifest và chia text.
    pieces = list(markdown_blocks(docs, budget))
    # Không có bảng thì trả dữ liệu cũ để không thay đổi hành vi ingestion.
    if not any(isinstance(piece, StructuredBlock) for piece in pieces):
        # None báo caller không có manifest mới cần lưu.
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
    # Bản index dùng chunks; bản content toàn văn và manifest dùng tóm tắt/re-index.
    return for_index(pieces), content, manifest


# Đầu vào: chữ loader, chart block, hàng xóm trước/sau. Đầu ra: offset chèn và warning tùy chọn.
def _position(text, block, previous, following):
    # Dò mốc trong chính chữ của loader: caption duy nhất, sau đó các dòng lân cận theo
    # thứ tự block PDF. Không sắp lại cột, không xóa chữ khi bbox của chữ đè lên chart.
    # Ưu tiên caption có bằng chứng để gắn hình với đúng phần văn bản.
    caption = block['metadata'].get('caption')
    # Danh sách mốc thử theo ưu tiên, mỗi mốc kèm hướng chèn trước/sau.
    anchors = []
    # Chỉ dò caption khi extractor có tìm được nội dung, không tự tạo tiêu đề.
    if caption:
        # Caption thuộc block ngay trước hình thì chèn sau caption.
        after = any(caption in b['content'] for b in previous[:1])
        # Thêm caption vào đầu danh sách mốc để ưu tiên hơn dòng chữ lân cận.
        anchors.append((caption, after))
    # Thử mốc phía sau để chèn trước; thử mốc phía trước để chèn sau.
    for neighbors, after in ((following, False), (previous, True)):
        # Giới hạn tìm trong ba block gần nhất, tránh kéo hình sang đoạn xa.
        for neighbor in neighbors[:3]:
            # Tách mốc theo dòng để chịu được loader ghép/tách paragraph khác nhau.
            lines = neighbor['content'].strip().splitlines()
            # Không tạo regex từ block rỗng.
            if lines:
                # Chọn mép block gần chart nhất để vị trí chèn bám ngữ cảnh.
                anchors.append((lines[-1] if after else lines[0], after))
    # Thử lần lượt các mốc đã ưu tiên.
    for anchor, after in anchors:
        # Chuẩn hóa mốc thành từ để khoảng trắng khác nhau vẫn khớp.
        words = anchor.split()
        # Mốc rỗng không đủ bằng chứng xác định vị trí.
        if not words:
            continue
        # Escape từ gốc rồi cho phép khoảng trắng linh hoạt giữa các từ.
        pattern = r'\s+'.join(map(re.escape, words))
        # Đếm mọi vị trí, không chọn bừa lần xuất hiện đầu tiên.
        hits = list(re.finditer(pattern, text))
        # Chỉ tin mốc duy nhất; nhiều mốc phải thử ứng viên khác hoặc báo hạn chế.
        if len(hits) == 1:
            return (hits[0].end() if after else hits[0].start()), None
    return len(text), 'No unique loader text anchor; attached at end of source page.'


# Đầu vào: trang loader, blocks và warnings dùng chung. Đầu ra: cặp offset/chart theo thứ tự.
def _chart_offsets(doc, blocks, warnings):
    # Tập hợp chart của trang hiện tại, không trộn offset giữa các trang.
    charts = []
    # Cần chỉ số để tìm hàng xóm trước và sau chart.
    for i, block in enumerate(blocks):
        # Text block chỉ làm mốc, không được chèn thành chart.
        if block['block_type'] != 'chart':
            continue
        before = [b for b in reversed(blocks[:i]) if b['block_type'] == 'text']
        after = [b for b in blocks[i + 1 :] if b['block_type'] == 'text']
        # Đối chiếu chữ thực của loader thay vì giả định bbox tương ứng offset ký tự.
        pos, warning = _position(doc.page_content, block, before, after)
        # Vị trí xấp xỉ phải đi kèm cảnh báo nguồn.
        if warning:
            block['metadata']['ordering_warning'] = warning
        if block['metadata'].get('ordering_warning'):
            warnings.append(f'{block["block_id"]}: {block["metadata"]["ordering_warning"]}')
        # Gắn offset vào chart để merge với bảng và chữ trên trang.
        charts.append((pos, block))
    # Chèn từ trái sang phải trong chuỗi nguồn, không đảo thứ tự text.
    return sorted(charts, key=lambda entry: entry[0])


# Đầu vào: một trang loader, chart/table cùng trang, report và budget.
# Đầu ra: danh sách (start, end, StructuredBlock); chart có start=end vì không xóa chữ.
def _page_entries(doc, blocks, tables, report, budget):
    # Hợp nhất các thao tác chèn chart và thay đúng đoạn bảng đã khớp.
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
    # Tạo table chunks với header/context riêng của từng bảng.
    for table in tables:
        # Nguồn được backend gắn từ UUID đã kiểm quyền, cùng nguồn được lặp vào chunk.
        table = {**table, 'source_url': f'/api/v1/files/{report["file_id"]}/content#page={table["page"]}'}
        # Xác định đoạn bảng và nhóm hàng có ngữ cảnh trước bước chia text thông thường.
        left, right, body, parts, meta = native_table(doc.page_content, table, budget)
        meta['source_url'] = f'/api/v1/files/{report["file_id"]}/content#page={table["page"]}'
        # Không khớp vị trí bảng chắc chắn thì đưa hạn chế vào báo cáo chung.
        if 'ordering_warning' in meta:
            report['warnings'].append(f'{table["table_id"]}: {meta["ordering_warning"]}')
        entries.append(
            (left, right, StructuredBlock(page_content=body, chunks=parts, metadata={**doc.metadata, **meta}))
        )
    # Sắp theo offset nguồn; thao tác chèn không tiêu thụ chữ đi trước thao tác thay cùng vị trí.
    return sorted(entries, key=lambda e: (e[0], e[1]))


# Đầu vào: text docs và báo cáo extraction. Đầu ra: blocks theo thứ tự loader, có bảng/chart.
def merge_loader_pages(docs, report, budget):
    # Trang của PDFLoader đánh từ 0, nguồn MCP đánh từ 1. Mode single dùng dấu phân trang.
    # Nhóm chart/text PDF theo trang 1-based trước khi đối chiếu loader.
    by_page = defaultdict(list)
    # Mỗi block nguồn giữ trang, bbox và nội dung để tìm mốc chèn.
    for block in report['blocks']:
        # Giữ thứ tự detector trong cùng trang.
        by_page[block['page']].append(block)
    # Loader single-mode cần có dấu phân trang để lập ánh xạ an toàn.
    if len(docs) == 1 and 'page' not in docs[0].metadata:
        parts = docs[0].page_content.split('\f')
        # Chỉ chấp nhận tách form-feed khi số trang khớp PDF thật.
        if len(parts) == report['total_pages']:
            docs = [
                Document(page_content=part, metadata={**docs[0].metadata, 'page': i}) for i, part in enumerate(parts)
            ]
    # Thu số trang loader để kiểm tra đầy đủ và đúng thứ tự.
    pages = [doc.metadata.get('page') for doc in docs]
    # Thiếu/nhầm trang thì không chèn hình vào vị trí suy đoán.
    if pages != list(range(report['total_pages'])):
        # Không xác định được trang từ loader tùy biến: vẫn giữ chart trong manifest
        # cho tóm tắt toàn file và giữ nguyên chữ để index. Báo rõ thiếu chart trong index.
        # Báo rõ nội dung index chưa có đủ chart/table, dù manifest vẫn giữ extraction.
        report['complete'] = False
        report['warnings'].append('Loader page mapping unavailable; charts retained in manifest only.')
        # Trả danh sách tương thích pipeline embedding hiện tại.
        return docs

    tables = defaultdict(list)
    for table in report.get('tables', []):
        tables[table['page']].append(table)
    # Danh sách đầu ra giữ xen kẽ chữ, chart và bảng theo vị trí trang.
    pieces = []
    # Đổi chỉ số loader sang trang 1-based đúng với báo cáo PDF.
    for index, doc in enumerate(docs, start=1):
        # Chỉ truyền chart/bảng cùng trang để không ghép nhầm nguồn.
        entries = _page_entries(doc, by_page[index], tables[index], report, budget)
        # Chỉ tiêu thụ đoạn chữ của bảng đã khớp đủ; chart tại offset bên trong bảng vẫn giữ riêng.
        # Offset chữ chưa tiêu thụ trong trang/document hiện tại.
        start = 0
        # Duyệt các đoạn cần chèn/thay theo thứ tự offset đã sắp.
        for left, right, piece in entries:
            # Phần chữ trước bảng vẫn cần được giữ để index và tóm tắt.
            if left > start:
                pieces.append(Document(page_content=doc.page_content[start:left], metadata=doc.metadata))
            # Thêm chart/table đã đóng gói đúng vị trí giữa chữ nguồn.
            pieces.append(piece)
            # Offset chỉ tiến tới phần đã tiêu thụ, không lùi khi chart nằm trong vùng bảng.
            start = max(start, right)
        # Trang không có bảng/chart và phần chữ cuối trang đều được giữ.
        if start < len(doc.page_content) or not entries:
            pieces.append(Document(page_content=doc.page_content[start:], metadata=doc.metadata))
    # Thứ tự manifest khớp thứ tự đọc thực tế, kể cả hai hình ở hai cột.
    chart_positions = {
        p.metadata['chart_id']: i
        for i, p in enumerate(pieces)
        if isinstance(p, StructuredBlock) and p.metadata['content_type'] == 'chart'
    }
    report['charts'].sort(key=lambda item: chart_positions[item['chart_id']])
    # Trả blocks để pack lưu toàn văn và for_index phát chunks nguyên vẹn.
    return pieces


# Đầu vào: blocks có cấu trúc và report. Đầu ra: content toàn văn + manifest chứa offset/chunks.
def pack(pieces, report):
    # Chỉ lưu offset, loại và metadata để tái tạo đúng chunk từ file.data.content, kể cả khi
    # collection tạm mất. File SQL và manifest dùng cùng vòng đời và cùng ACL.
    # Tạo bảng offset của từng block trong chuỗi toàn văn sẽ lưu SQL.
    spans, offset = [], 0
    # Duyệt đúng thứ tự đọc đã merge để restore tái tạo không đổi vị trí.
    for doc in pieces:
        # Mốc cuối không bao gồm hai newline nối giữa các block.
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
        # Lưu phạm vi và metadata của block bên cạnh content cùng vòng đời file.
        spans.append(span)
        # Bù đúng hai newline mà phép join toàn văn thêm vào.
        offset = end + 2
    content = '\n\n'.join(doc.page_content for doc in pieces)
    return content, {**report, 'spans': spans}


# Đầu vào: file SQL đã qua ACL. Đầu ra: docs/chunks cho Knowledge hoặc re-index.
def restore(file):
    # Chỉ nhận file đọc từ SQL sau kiểm quyền; bỏ qua các marker do client gửi trong file.meta.
    # Chỉ tin manifest lưu ở backend, không nhận marker cấu trúc do client giả mạo.
    manifest = file.data['chart_manifest']
    # Dùng toàn văn cùng phiên bản manifest để offset không trỏ sai nội dung.
    content = file.data['content']
    # Danh sách đầu ra giữ xen kẽ chữ, chart và bảng theo vị trí trang.
    pieces = []
    # Khôi phục từng đoạn theo thứ tự đã lưu.
    for span in manifest['spans']:
        # Cắt nguyên block từ toàn văn, giữ cả nhãn và số liệu.
        body = content[span['start'] : span['end']]
        # Cả bảng và chart đều phải trở lại dạng có ranh giới được bảo vệ.
        if span['chart'] or span.get('table'):
            pieces.append(
                StructuredBlock(page_content=body, metadata=span['metadata'], chunks=span.get('chunks', [body]))
            )
        else:
            pieces.append(Document(page_content=body, metadata=span['metadata']))
    # Đổi blocks thành atomic chunks, tránh mất header khi sao chép sang Knowledge.
    return for_index(pieces)


# Đầu vào: toàn văn và manifest. Đầu ra: chuỗi chuẩn hóa để caller tính hash ingestion.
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


# Đầu vào: file đã kiểm quyền, đường dẫn Storage, docs loader, budget.
# Đầu ra: docs cho index, content đầy đủ, manifest; lỗi sidecar vẫn giữ text ingestion.
async def enrich(file, path, docs, chunk_size):
    # Chỉ gửi tệp do Storage trả về sau khi index_file kiểm quyền. URL và khóa do admin đặt.
    try:
        base = os.environ['CHART_INGESTION_URL'].rstrip('/')
        key = os.environ['CHART_INGESTION_KEY']

        # Đầu vào đóng trên path của Storage. Đầu ra: byte PDF trong giới hạn hoặc ValueError.
        def read_limited():
            limit = int(os.getenv('CHART_MAX_PDF_BYTES', '25000000'))
            with Path(path).open('rb') as stream:
                content = stream.read(limit + 1)
            # Đọc dư một byte để phát hiện tệp vượt hạn mức thay vì xử lý PDF bị cắt cụt.
            if len(content) > limit:
                raise ValueError('PDF exceeds configured size limit.')
            # Trả byte nguyên vẹn; không sửa PDF gốc.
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
            # HTTP lỗi phải vào nhánh fail-open, không parse nhầm error JSON thành kết quả chart.
            response.raise_for_status()
            # Nhận structured extraction, chưa tạo embedding ở sidecar.
            report = response.json()
        # Chặn phản hồi sai tài liệu trước khi ghép vào nội dung file hiện tại.
        if report['file_id'] != file.id:
            raise ValueError('Source file mismatch.')
        # Hợp nhất ở ranh giới sau parsing và trước chunking của RAG.
        pieces = merge_loader_pages(docs, report, chunk_size)
        # Không lưu trùng bản blocks; pack sẽ lưu spans tương ứng toàn văn loader đã merge.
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
        # Khi enrichment lỗi, dùng lại nguyên text docs để upload tiếp tục.
        pieces = docs
    # Bảo vệ thêm bảng Markdown mà loader đã đọc được, kể cả khi sidecar lỗi.
    pieces = list(markdown_blocks(pieces, chunk_size))
    # Đóng gói toàn văn và ranh giới chunks để lần re-index giữ đúng ngữ cảnh.
    content, manifest = pack(pieces, report)
    # Bản index dùng chunks; bản content toàn văn và manifest dùng tóm tắt/re-index.
    return for_index(pieces), content, manifest
