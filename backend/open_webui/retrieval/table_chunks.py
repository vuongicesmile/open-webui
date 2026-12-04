import hashlib
import json
import re


# Đầu vào: header, delimiter, hàng Markdown, ngân sách ký tự và context.
# Đầu ra: list[str]; ví dụ mỗi phần đều có Product | Quantity trước Aurora | 417.
def split_rows(header, divider, rows, budget, context=''):
    # Mỗi phần bắt đầu lại bằng tên cột + dòng phân cách; một hàng quá dài vẫn nguyên vẹn.
    # Ngữ cảnh lặp trong chính nội dung embedding, ngân sách tính cả phần này.
    prefix = (context + '\n\n' if context else '') + header + '\n' + divider
    # Tích lũy các chunk hoàn chỉnh; không cắt ngang nội dung một hàng.
    chunks = []
    # Khởi tạo/reset chunk với đầy đủ context và header trước khi thêm hàng.
    current = prefix
    # Xử lý lần lượt từng hàng để giữ thứ tự dữ liệu gốc.
    for row in rows:
        # Chỉ đóng chunk đã có dữ liệu; một hàng quá lớn vẫn được giữ nguyên cùng header.
        if current != prefix and len(current) + 1 + len(row) > budget:
            # Lưu chunk đã đủ context trước khi chuyển sang nhóm hàng tiếp theo.
            chunks.append(current)
            # Khởi tạo/reset chunk với đầy đủ context và header trước khi thêm hàng.
            current = prefix
        # Ghép trọn hàng và ký tự xuống dòng, không tách giá trị khỏi tên cột.
        current += '\n' + row
    # Lưu chunk đã đủ context trước khi chuyển sang nhóm hàng tiếp theo.
    chunks.append(current)
    # Trả các phần đã bảo vệ ranh giới để StructuredChunk bỏ qua splitter thường.
    return chunks


# Đầu vào: các ô dạng chuỗi. Đầu ra: một hàng Markdown an toàn với ký tự phân cột.
def _row(cells):
    # Escape dấu phân cột và giữ nội dung nhiều dòng trong cùng ô Markdown.
    values = [value.replace('\\', '\\\\').replace('|', '\\|').replace('\n', '<br>') for value in cells]
    return '| ' + ' | '.join(values) + ' |'


# Đầu vào: chữ loader của trang, PDFTable dạng dict và ngân sách ký tự.
# Đầu ra: start/end, toàn bảng, các chunk có context và metadata nguồn.
def native_table(text, table, budget):
    # Chỉ thay đúng đoạn mà loader trả về đủ các ô liên tiếp, đúng thứ tự.
    # Nếu không có mốc duy nhất, giữ chữ gốc và gắn thêm bảng đã đọc ở cuối trang.
    # Lấy ma trận đã trích xuất; không dùng LLM suy đoán tên cột hoặc số liệu.
    headers, rows = table['headers'], table['rows']
    # Tương thích bảng cũ chưa có header_page; mặc định header nằm ngay trang hiện tại.
    header_page = table.get('header_page', table['page'])
    # Trang nối bảng không in lại header thì chỉ tìm các hàng thực sự hiện diện.
    # Khớp bằng chữ nguồn trước khi tách con khỏi cha; tránh mất mốc khi rows có tham chiếu bảng con.
    source_rows = table.get('source_rows') or rows
    printed = (headers, *source_rows) if header_page == table['page'] else source_rows
    # Escape nội dung ô trước khi tạo regex, tránh số/dấu ngoặc biến thành cú pháp tìm kiếm.
    words = [re.escape(w) for row in printed for cell in row for w in cell.split()]
    # Cho phép loader đổi khoảng trắng/xuống dòng, nhưng phải khớp đủ ranh giới từ.
    pattern = r'(?<!\S)' + r'\s+'.join(words) + r'(?!\S)'
    # Tìm vị trí nguyên bảng trong chữ nguồn để thay đúng đoạn, không mất văn bản khác.
    matches = re.finditer(pattern, text)
    # Lấy kết quả đầu; kiểm tra tiếp bên dưới để loại trường hợp khớp nhiều vị trí.
    match = next(matches, None)
    # Mặc định chèn cuối trang và không xóa chữ nào nếu không có mốc tin cậy.
    start = end = len(text)
    # Metadata giữ nguồn và tên cột ở kiểu vô hướng phù hợp vector store.
    meta = {
        'content_type': 'table',
        'table_id': table['table_id'],
        'page_number': table['page'],
        'header_page': header_page,
        'bbox': json.dumps(table['bbox']),
        'table_headers': json.dumps(headers, ensure_ascii=False),
    }
    head, divider, body = _row(headers), _row(['---'] * len(headers)), [_row(row) for row in rows]
    # Loader có thể đã trả Markdown; thử đối chiếu ma trận ô thay vì chữ phẳng.
    if not match and '|' in text:
        # Chuẩn hóa cả header và dữ liệu để không nhầm hai bảng có cùng tên cột.
        expected = [_cells(head), *map(_cells, body)]
        spans = [
            (a, b)
            for a, b, _, _ in markdown_tables(text, budget)
            if [_cells(line) for i, line in enumerate(text[a:b].splitlines()) if i != 1] == expected
        ]
        # Chỉ thay nội dung khi xác định được đúng một bảng tương ứng.
        if len(spans) == 1:
            # Ghi phạm vi bảng Markdown gốc để adapter thay bằng StructuredBlock.
            start, end = spans[0]
    # Chữ phẳng phải có duy nhất một vị trí khớp trước khi cho phép thay thế.
    if match and next(matches, None) is None:
        # Giữ hai offset dùng cắt chữ trước/sau bảng mà không đổi thứ tự trang.
        start, end = match.span()
    # Không có vùng thay thế chắc chắn thì báo hạn chế thứ tự thay vì đoán.
    elif start == end:
        meta['ordering_warning'] = (
            'Table cell text has no unique contiguous match on source page; original text retained.'
        )
    # Chỉ đưa chữ có bằng chứng từ nguồn; thiếu caption/đơn vị thì giữ trống.
    # Lấy heading/caption/before/after do bộ liên kết không gian đọc được từ PDF.
    context = table.get('context', {})
    # Chỉ lưu context có nội dung, không tạo nhãn/đơn vị giả khi nguồn thiếu.
    meta.update({key: value for key, value in context.items() if value})
    # Đưa trang, ID và context vào chính text embedding; chỉ có metadata là chưa đủ.
    prefix = '\n'.join(
        [
            f'Table {table["table_id"]} — page {table["page"]}, header page {header_page}',
            *(f'{key}: {value}' for key, value in context.items() if value),
        ]
    )
    # Mọi nhóm hàng được lặp context và header ngay tại bước tạo chunk.
    # Chunk con phải mang đường dẫn và ngữ cảnh hàng cha để số liệu không bị hiểu độc lập.
    if table.get('parent_table_id'):
        meta['parent_table_id'] = table['parent_table_id']
        meta['parent_cell'] = json.dumps(table['parent_cell'])
        meta['table_path'] = json.dumps(table['table_path'], ensure_ascii=False)
        meta['parent_context'] = table['parent_context']
        prefix += '\nTable path: ' + ' > '.join(table['table_path']) + '\n' + table['parent_context']
    chunks = split_rows(head, divider, body, budget, prefix)
    # Kiểm tra phần vượt ngân sách do một hàng/context không thể chia an toàn.
    if any(len(chunk) > budget for chunk in chunks):
        # Giữ nguyên một hàng không thể chia giữa các cột; metadata báo vượt ngân sách.
        meta['chunk_size_warning'] = 'One complete table row plus its column header exceeds the character budget.'
    # Bản toàn văn chỉ giữ một bảng; bản index dùng các nhóm hàng có ngữ cảnh lặp.
    return start, end, '\n'.join([head, divider, *body]), chunks, meta


# Với Markdown do loader trả sẵn, cặp header + delimiter xác định bảng. Dấu pipe đã escape là chữ trong ô.
_DIVIDER = re.compile(r':?-{3,}:?')
_FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})')


# Đầu vào: một dòng Markdown. Đầu ra: ô theo thứ tự, bỏ pipe viền ngoài.
def _cells(line):
    # Bỏ khoảng trắng ngoài để xử lý cả bảng có thụt lề.
    line = line.strip()
    # Không có dấu phân cột thì không coi đây là hàng bảng.
    if '|' not in line:
        # Trả không có ô để detector bỏ qua dòng văn bản thường.
        return []
    # Pipe có escape là nội dung ô, không phải ranh giới cột.
    cells = re.split(r'(?<!\\)\|', line)
    # Pipe mở đầu sinh ô rỗng kỹ thuật, cần bỏ để đếm cột đúng.
    if cells and cells[0] == '':
        # Bỏ ô kỹ thuật ở viền trái, giữ các ô trống ở giữa.
        cells.pop(0)
    # Pipe cuối dòng cũng sinh ô kỹ thuật ngoài bảng.
    if cells and cells[-1] == '':
        # Bỏ ô viền phải, không dịch vị trí dữ liệu các cột.
        cells.pop()
    # Chuẩn hóa khoảng trắng quanh từng ô mà giữ nguyên chữ và số bên trong.
    return [cell.strip() for cell in cells]


# Đầu vào: chữ loader và ngân sách ký tự. Đầu ra: iterator offset, chunks, metadata.
# Ví dụ bảng dài chia nhiều phần nhưng tên cột và đoạn giải thích có mặt ở mỗi phần.
def markdown_tables(text, budget):
    # Phát hiện trước splitter; bỏ qua ví dụ nằm trong code fence và chữ thường chứa dấu |.
    # Giữ ký tự xuống dòng để offset trả về vẫn đúng trong chuỗi gốc.
    lines = text.splitlines(keepends=True)
    # Mốc đầu dòng đầu tiên là 0; các mốc sau là tổng độ dài dòng trước.
    offsets = [0]
    # Dựng bảng tra offset một lần, tránh tính lại khi phát hiện nhiều bảng.
    for line in lines:
        # Cộng cả xuống dòng để cắt đúng nguyên văn nguồn.
        offsets.append(offsets[-1] + len(line))
    # Con trỏ dòng hiện tại, tăng sau mỗi ứng viên hoặc bảng đã đọc.
    i = 0
    # Trạng thái code fence; nội dung ví dụ code không được index như bảng thật.
    fence = ''
    # Cần tối thiểu header, delimiter và một hàng dữ liệu.
    while i + 2 < len(lines):
        # Nhận diện dấu mở/đóng khối code Markdown trước khi dò header.
        marker = _FENCE.match(lines[i])
        # Cập nhật trạng thái code rồi bỏ qua dòng fence.
        if marker:
            # Lấy chuỗi backtick hoặc dấu ngã để so khớp loại fence.
            mark = marker[1]
            # Chưa ở trong code thì đây là fence mở.
            if not fence:
                # Ghi loại và độ dài fence để tránh đóng nhầm khối code.
                fence = mark
            # Chỉ đóng khi cùng loại, đủ dài và không có chữ theo sau.
            elif mark.startswith(fence) and not lines[i][marker.end() :].strip():
                # Trạng thái code fence; nội dung ví dụ code không được index như bảng thật.
                fence = ''
            # Chuyển sang dòng kế để vòng lặp luôn tiến lên khi chưa thấy bảng.
            i += 1
            # Bỏ ứng viên không hợp lệ/code fence, tiếp tục dò phần còn lại.
            continue
        # Chỉ đọc tên cột bên ngoài khối code.
        headers = _cells(lines[i]) if not fence else []
        # Yêu cầu ít nhất hai cột và dòng delimiter ngay dưới header.
        dividers = _cells(lines[i + 1]) if len(headers) >= 2 else []
        # Số cột và cú pháp ---/:---: phải hợp lệ để tránh nhầm câu văn có pipe.
        if not dividers or len(dividers) != len(headers) or not all(_DIVIDER.fullmatch(x) for x in dividers):
            # Chuyển sang dòng kế để vòng lặp luôn tiến lên khi chưa thấy bảng.
            i += 1
            # Bỏ ứng viên không hợp lệ/code fence, tiếp tục dò phần còn lại.
            continue
        # Dữ liệu bắt đầu ngay sau header và delimiter.
        end = i + 2
        # Chỉ nhận các hàng liên tiếp có đúng số cột.
        while end < len(lines) and len(_cells(lines[end])) == len(headers):
            # Mở rộng bảng thêm một hàng đã xác thực cấu trúc.
            end += 1
        # Chỉ phát ra bảng nếu có ít nhất một hàng dữ liệu.
        if end > i + 2:
            # Bỏ newline cuối từng hàng để split_rows tự ghép đúng một lần.
            body = [line.rstrip('\r\n') for line in lines[i + 2 : end]]
            # Giữ toàn bảng nguyên văn cho ID và bản nội dung đầy đủ.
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
            # Hash nội dung giúp phân biệt bảng thay đổi; offset phân biệt hai bảng giống nhau.
            digest = hashlib.sha256(content.encode()).hexdigest()[:12]
            # Trả vị trí và chunks để adapter giữ chữ ngoài bảng theo thứ tự gốc.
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
        # Tiếp tục sau bảng vừa nhận diện, tránh sinh lại cùng bảng.
        i = end
