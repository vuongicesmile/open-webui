import hashlib
import json
import re


def split_rows(header, divider, rows, budget, context=''):
    # Mỗi phần bắt đầu lại bằng tên cột + dòng phân cách; một hàng quá dài vẫn nguyên vẹn.
    # Ngữ cảnh lặp trong chính nội dung embedding, ngân sách tính cả phần này.
    prefix = (context + '\n\n' if context else '') + header + '\n' + divider
    chunks = []
    current = prefix
    for row in rows:
        if current != prefix and len(current) + 1 + len(row) > budget:
            chunks.append(current)
            current = prefix
        current += '\n' + row
    chunks.append(current)
    return chunks


def _row(cells):
    # Escape dấu phân cột và giữ nội dung nhiều dòng trong cùng ô Markdown.
    values = [value.replace('\\', '\\\\').replace('|', '\\|').replace('\n', '<br>') for value in cells]
    return '| ' + ' | '.join(values) + ' |'


def native_table(text, table, budget):
    # Chỉ thay đúng đoạn mà loader trả về đủ các ô liên tiếp, đúng thứ tự.
    # Nếu không có mốc duy nhất, giữ chữ gốc và gắn thêm bảng đã đọc ở cuối trang.
    headers, rows = table['headers'], table['rows']
    header_page = table.get('header_page', table['page'])
    printed = (headers, *rows) if header_page == table['page'] else rows
    words = [re.escape(w) for row in printed for cell in row for w in cell.split()]
    pattern = r'(?<!\S)' + r'\s+'.join(words) + r'(?!\S)'
    matches = re.finditer(pattern, text)
    match = next(matches, None)
    start = end = len(text)
    meta = {
        'content_type': 'table',
        'table_id': table['table_id'],
        'page_number': table['page'],
        'header_page': header_page,
        'bbox': json.dumps(table['bbox']),
        'table_headers': json.dumps(headers, ensure_ascii=False),
    }
    head, divider, body = _row(headers), _row(['---'] * len(headers)), [_row(row) for row in rows]
    if not match and '|' in text:
        expected = [_cells(head), *map(_cells, body)]
        spans = [
            (a, b)
            for a, b, _, _ in markdown_tables(text, budget)
            if [_cells(line) for i, line in enumerate(text[a:b].splitlines()) if i != 1] == expected
        ]
        if len(spans) == 1:
            start, end = spans[0]
    if match and next(matches, None) is None:
        start, end = match.span()
    elif start == end:
        meta['ordering_warning'] = (
            'Table cell text has no unique contiguous match on source page; original text retained.'
        )
    # Chỉ đưa chữ có bằng chứng từ nguồn; thiếu caption/đơn vị thì giữ trống.
    context = table.get('context', {})
    meta.update({key: value for key, value in context.items() if value})
    prefix = '\n'.join(
        [
            f'Table {table["table_id"]} — page {table["page"]}, header page {header_page}',
            *(f'{key}: {value}' for key, value in context.items() if value),
        ]
    )
    chunks = split_rows(head, divider, body, budget, prefix)
    if any(len(chunk) > budget for chunk in chunks):
        # Giữ nguyên một hàng không thể chia giữa các cột; metadata báo vượt ngân sách.
        meta['chunk_size_warning'] = 'One complete table row plus its column header exceeds the character budget.'
    return start, end, '\n'.join([head, divider, *body]), chunks, meta


# Với Markdown do loader trả sẵn, cặp header + delimiter xác định bảng. Dấu pipe đã escape là chữ trong ô.
_DIVIDER = re.compile(r':?-{3,}:?')
_FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})')


def _cells(line):
    line = line.strip()
    if '|' not in line:
        return []
    cells = re.split(r'(?<!\\)\|', line)
    if cells and cells[0] == '':
        cells.pop(0)
    if cells and cells[-1] == '':
        cells.pop()
    return [cell.strip() for cell in cells]


def markdown_tables(text, budget):
    # Phát hiện trước splitter; bỏ qua ví dụ nằm trong code fence và chữ thường chứa dấu |.
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    i = 0
    fence = ''
    while i + 2 < len(lines):
        marker = _FENCE.match(lines[i])
        if marker:
            mark = marker[1]
            if not fence:
                fence = mark
            elif mark.startswith(fence) and not lines[i][marker.end() :].strip():
                fence = ''
            i += 1
            continue
        headers = _cells(lines[i]) if not fence else []
        dividers = _cells(lines[i + 1]) if len(headers) >= 2 else []
        if not dividers or len(dividers) != len(headers) or not all(_DIVIDER.fullmatch(x) for x in dividers):
            i += 1
            continue
        end = i + 2
        while end < len(lines) and len(_cells(lines[end])) == len(headers):
            end += 1
        if end > i + 2:
            body = [line.rstrip('\r\n') for line in lines[i + 2 : end]]
            content = text[offsets[i] : offsets[end]]
            # Heading và đoạn sát bảng giúp hiểu kỳ báo cáo, đơn vị, ngoại lệ khi chỉ lấy một chunk.
            heading = next((line.strip() for line in reversed(lines[:i]) if line.lstrip().startswith('#')), '')
            before = ''.join(
                line for line in lines[max(0, i - 3) : i] if '|' not in line and not _FENCE.match(line)
            ).strip()
            after = ''.join(line for line in lines[end : end + 3] if '|' not in line and not _FENCE.match(line)).strip()
            context = '\n'.join(
                f'{key}: {value}'
                for key, value in (('Section', heading), ('Before table', before), ('After table', after))
                if value
            )
            chunks = split_rows(lines[i].rstrip('\r\n'), lines[i + 1].rstrip('\r\n'), body, budget, context)
            digest = hashlib.sha256(content.encode()).hexdigest()[:12]
            yield (
                offsets[i],
                offsets[end],
                chunks,
                {
                    'content_type': 'table',
                    'table_id': f'md-{offsets[i]}-{digest}',
                    'table_headers': json.dumps(headers, ensure_ascii=False),
                },
            )
        i = end
