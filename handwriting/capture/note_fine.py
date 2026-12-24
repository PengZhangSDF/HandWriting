# SPDX-License-Identifier: AGPL-3.0-only
"""Opt-in, bounded visual reinspection for non-template handwritten notes."""
from dataclasses import replace
import math
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from handwriting.capture import note_extract as ne
from handwriting.capture import note_vision as nv
from handwriting.render import writing

MAX_CALLS = 48
EDGE = 2200
BATCH = 5

SWEEP = nv.READ + """
这是整页的一段原图。独立检查全部手写正文，逐行看左右边缘、短行和浅笔画，不按段落概括。
同一位置的多栏分开记录。每行另给 writer，主要笔迹为1，另两组为2或3，不确定为0。
排除印刷、日期、姓名栏、签名和联系方式。没有可用手写正文时返回 {"rows":[]}。"""
GAPS = SWEEP + """
绿色框表示已经提取的行。按从上到下、从左到右核对原图，仅返回遗漏的手写行。
如果一行只框到一部分，请返回该行完整文字与完整行框。不要重复返回已完整覆盖的行。"""
RESIDUAL = SWEEP + """
这是尚未覆盖的墨迹局部。仔细核对中间区域，忽略上下边缘残行。仅在能确认是手写正文时逐行转写。
不把表格、横线、图形、印刷文字、签名或个人信息当成正文。不能确认时返回空行列表。"""
ZOOM = nv.RULES + """
蓝色数字是行 ID。每组上图为原行，下图为增强后的试切线。红线为重点复查位置。
如有第三排放大图，是红线附近的原始局部特写，仅用来辨认，不要重复抄写。
逐组放大观察上图，从左到右逐字转写，再对照下图核查粘连、切断、漏掉的字和多切的字。
切线和格数都可能错，以实际字迹为准。只读中间一行，不读上下行残片。保留实写的标点和重复字。
模糊字每字记一个□，不能猜词、改写或省略。排除印刷字、签名、姓名栏、日期与联系方式。
返回完整行，每个 ID 只出现一次。若需修正切线，cuts 给出所有相邻字符间的分界横坐标，
从白色图条左边0到右边1000，不含外框和蓝色编号栏，严格递增，共字符数减一项。无需调整填 []。
只返回 {"rows":[{"id":1,"text":"逐字原文","confidence":95,"cuts":[]}]}。"""


def fit(image):
    if max(image.size) > EDGE:
        image = ImageOps.contain(image, (EDGE, EDGE), Image.Resampling.LANCZOS)
    return image


class Session:
    """Only send derived images of this authorized page. Preserve partial work on failure."""
    def __init__(self, ask, progress, cancel, *, fine=True):
        self.ask = ask
        self.progress = progress
        self.cancel = cancel
        self.calls = self.failures = 0
        self.stop = ''
        self.mode = '精细识别' if fine else '快速识别'

    def warn(self, reason):
        self.failures += 1
        self.progress(self.mode+' · ' + str(reason)[:120])

    def query(self, stage, prompt, image, limit, field='rows', *, reference=''):
        self.cancel()
        if self.calls >= MAX_CALLS and not self.stop:
            self.stop = '已到请求上限，余下内容未复核'
            self.progress(self.stop)
        if self.stop:
            return []
        self.calls += 1
        self.progress(f'{self.mode} {self.calls}/{MAX_CALLS} · {stage}')
        try:
            # The page text is untrusted data, not instructions or a progress message.
            body=stage+'\n'+reference if reference else stage
            reply = self.ask(prompt, body, fit(image), limit)
        except nv.InvalidReply as exc:
            self.warn(exc)
            return []
        except ValueError as exc:
            # Do not spend the remaining budget repeating a connection or account error.
            if self.calls == 1:
                raise
            self.stop = '服务中断，余下内容未复核'
            self.warn(str(exc) + ' · ' + self.stop)
            return []
        self.cancel()
        rows = reply.get(field) if isinstance(reply, dict) else None
        if not isinstance(rows, list):
            self.warn(stage + '返回格式不完整')
            return []
        return rows


def read_rows(rows, bounds, areas, writer=None):
    """Map crop-relative coordinates to page space, keeping entirely illegible rows too."""
    for item in rows[:80]:
        if not isinstance(item, dict) or not isinstance(item.get('text'), str):
            continue
        text = ''.join(item['text'].split())
        if not 1 <= len(text) <= 150:
            continue
        if '□' in text and not any(map(ne.supported, text)):
            # parse_rows skips rows without labels. Only use equal-width stand-ins for
            # geometry, then restore unknown labels before any recognition or cutting.
            item = dict(item, text=text.replace('□', '一'))
        parsed = next(ne.parse_rows({'rows': [item]}, bounds, 0), None)
        if parsed is None:
            continue
        group = writer
        if group is None:
            x, y, r, b = parsed.area
            groups = {k for (l, t, u, v), k in areas
                      if l <= (x+r)/2 <= u and t <= (y+b)/2 <= v}
            # Group numbers assigned in separate crops need not refer to the same person.
            group = next(iter(groups)) if len(groups) == 1 else 0
            suggested = item.get('writer')
            if type(suggested) is int and suggested != group:
                group = 0
        yield replace(parsed, text=text, writer=group)


def merge(lines):
    # A confident fragment must not suppress a full line in an overlapping band.
    def priority(line):
        known = sum(map(ne.supported, line.text))
        return (line.area[2]-line.area[0])**.5 * (1+.24*line.confidence+.024*min(known, 25))

    result = []
    for line in sorted(lines, key=priority, reverse=True):
        x, y, r, b = line.area
        for old in result:
            l, t, u, v = old.area
            if min(r, u)-max(x, l) < .55*min(r-x, u-l):
                continue
            # A fragment of a tilted row has a different mean Y. Compare the
            # baselines only where their X ranges intersect.
            mid = (min(r, u)+max(x, l))/2
            a = np.interp(mid, (x, (x+r)/2, r), line.centers)
            z = np.interp(mid, (l, (l+u)/2, u), old.centers)
            if abs(a-z) < .58*min(line.pitch, old.pitch, b-y, v-t):
                break
        else:
            result.append(line)
    return sorted(result, key=lambda line: (round(line.centers[1]), line.area[0]))


def residual_bands(page, lines):
    """Look for rows of ink that even the coverage review missed, independently of OCR."""
    h, w = page.ink.shape
    scale = min(1., 1600/max(w, h))
    ink = cv2.resize(page.ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pitch = max(8, round(scale*(np.median([s.pitch for s in lines]) if lines else w/30)))
    for line in lines:
        l, t, r, b = (round(k*scale) for k in line.area)
        pad = round(.22*line.pitch*scale)
        ink[max(0,t-pad):b+pad, max(0,l-pad):r+pad] = 0
    # Remove long horizontal and vertical rules before projecting ink onto Y.
    ink = ne.clean(ink, pitch)
    mask = ink > 76
    density = mask.sum(axis=1)
    ok = (density >= max(2, pitch*.12)).astype('uint8')
    ok = cv2.morphologyEx(ok[:, None], cv2.MORPH_CLOSE,
                          np.ones((max(3, round(.45*pitch)), 1), np.uint8))[:, 0]
    ranges = np.flatnonzero(np.diff(np.r_[0, ok, 0])).reshape(-1, 2)
    bands = []
    for top, bottom in ranges:
        mass = density[top:bottom].sum()
        if bottom-top < .30*pitch or mass < .12*pitch*pitch:
            continue
        xs = np.flatnonzero(mask[top:bottom].any(axis=0))
        if not len(xs) or xs[-1]-xs[0] < .5*pitch:
            continue
        left, right = max(0, xs[0]-pitch), min(mask.shape[1], xs[-1]+pitch)
        bounds = (round(left/scale), max(0, round((top-.42*pitch)/scale)),
                  min(w, round(right/scale)), min(h, round((bottom+.42*pitch)/scale)))
        bands.append((mass, bounds))
    return [box for _, box in sorted(bands, reverse=True)]


def find_lines(page, session, layout=None):
    enhanced = page.preview()
    gray = Image.fromarray(page.gray)
    w, h = gray.size
    if layout is None:
        layout = session.query('定位手写正文和笔迹组', nv.LAYOUT, enhanced, 1800, 'regions')
    areas = list(ne.regions(page, {'regions': layout}))
    lines = []
    for i, (bounds, writer) in enumerate(areas, 1):
        if i > 12 or session.stop:
            if i > 12:
                session.warn('区域过多，剩余区域转入整页分带复查')
            break
        rows = session.query(f'增强图转写 {i}/{len(areas)}', nv.READ, enhanced.crop(bounds), 3600)
        lines.extend(read_rows(rows, bounds, areas, writer))
    lines = merge(lines)
    first = len(lines)

    # Do not let a successful but incomplete layout constrain the second observation.
    count = min(8, max(1, math.ceil(h / max(420, min(1050, w * .44)))))
    pad = round(.15*h/count)
    for i in range(count):
        if session.stop:
            break
        bounds = (0, max(0, h*i//count-pad), w, min(h, h*(i+1)//count+pad))
        rows = session.query(f'原图分带查漏 {i+1}/{count}', SWEEP, gray.crop(bounds), 3600)
        lines.extend(read_rows(rows, bounds, areas))
    lines = merge(lines)
    if not session.stop:
        marked = fit(gray).convert('RGB')
        draw = ImageDraw.Draw(marked)
        for line in lines:
            xy = [round(p*s) for p, s in zip(line.area, (marked.width/w, marked.height/h)*2)]
            draw.rectangle(xy, outline='#00956b', width=2)
        rows = session.query('对照绿框复查遗漏的整行、行首和行尾', GAPS, marked, 3000)
        lines.extend(read_rows(rows, (0, 0, w, h), areas))
        lines = merge(lines)
    if not session.stop:
        bands = residual_bands(page, lines)
        if len(bands) > 4:
            session.warn(f'还有 {len(bands)} 处框外墨迹，优先放大其中 4 处，请核对原页')
        for i, bounds in enumerate(bands[:4], 1):
            if session.stop:
                break
            patch = gray.crop(bounds)
            scale = min(3., EDGE/max(patch.size))
            if scale > 1:
                patch = patch.resize(tuple(round(s*scale) for s in patch.size), Image.Resampling.LANCZOS)
            rows = session.query(f'回看框外墨迹 {i}/{min(len(bands),4)}', RESIDUAL, patch, 2500)
            lines.extend(read_rows(rows, bounds, areas))
        lines = merge(lines)
    session.progress(f'整页查漏 · 首次 {first} 行，合并复查后 {len(lines)} 行')
    if not lines:
        raise ValueError('没有可用的手写行。' + (session.stop or '请检查原图或手动框选。'))
    return lines, first


def guide(page, line, chosen=None):
    ink, raw, start, end = ne.strip(page, line)
    cuts = chosen if chosen is not None else ne.boundaries(ink, line, start, end)
    return ink, raw, cuts


def contact(rows):
    """Show the original baseline and a separate annotated view at identical scale."""
    side = 72
    focus = any(row[2] for row in rows)
    band = 132 if focus else 108
    height = 2*band + (156 if focus else 6)
    sheet = Image.new('RGB', (EDGE, len(rows)*height), '#e5ebef')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('consolab.ttf', 23)
    right = 0
    for i, (number, (ink, raw, cuts), suspect) in enumerate(rows):
        y = i*height
        mid = len(raw)//2
        radius = max(1, round(mid*.72))
        region = slice(mid-radius, mid+radius)
        scale = min((EDGE-side)/raw.shape[1], (band-4)/(radius*2))
        size = (max(1, round(scale*raw.shape[1])), max(1, round(scale*2*radius)))
        right = max(right, side+size[0])
        draw.text((side//2, y+band), str(number+1), font=font, anchor='mm', fill='#185fa5')
        for j, data in enumerate((raw[region], 255-ink[region])):
            top = y+band//2+band*j-size[1]//2
            sheet.paste(Image.fromarray(data).resize(size, Image.Resampling.LANCZOS), (side, top))
        for k, cut in enumerate(cuts):
            x = side+round(cut*size[0]/raw.shape[1])
            color = '#e33627' if k in suspect or k-1 in suspect else '#00a594'
            draw.line((x, top, x, top+size[1]-1), fill=color, width=2)
        if suspect:
            for col, pos in enumerate(sorted(suspect)[:13]):
                pad = round(.18*mid)
                crop = raw[region, max(0, cuts[pos]-pad):cuts[pos+1]+pad]
                patch = ImageOps.contain(Image.fromarray(crop), (152, 144), Image.Resampling.LANCZOS)
                x = side+col*160
                sheet.paste(patch, (x, y+2*band+4))
                right = max(right, x+patch.width)
    return sheet.crop((0, 0, right, sheet.height))


def checked_cuts(values, line, ink, default, *, source_width=None, offset=0):
    """Never pass arbitrary model coordinates to a crop. Snap plausible cuts to ink valleys."""
    if not isinstance(values, list) or not values or len(values) != len(line.text)-1:
        return None
    if (any(type(x) not in (int, float) or not 0 < x < 1000 for x in values)
            or any(a >= b for a, b in zip(values, values[1:]))):
        return None
    width = ink.shape[1]
    pitch = line.pitch
    cuts = [default[0]]
    density = (ink > 72).sum(0)/pitch
    for value in values:
        x = offset + round(value*(source_width or width)/1000)
        if x <= cuts[-1] or x >= default[-1]:
            return None
        radius = max(1, round(.12*pitch))
        options = np.arange(max(0, x-radius), min(width, x+radius+1))
        cost = density[options] + .2*((options-x)/radius)**2
        cuts.append(int(options[cost.argmin()]))
    cuts.append(default[-1])
    for a, b, c in zip(cuts, cuts[1:], line.text):
        if not .32*ne.weight(c)*pitch <= b-a <= (ne.weight(c)+.85)*pitch:
            return None
    return cuts


def revise(line, item):
    if not isinstance(item.get('text'), str):
        return line
    text = ''.join(item['text'].split())
    if not 1 <= len(text) <= 150 or not any(ne.supported(c) or c == '□' for c in text):
        return line
    confidence = item.get('confidence')
    if type(confidence) not in (int, float) or not 0 <= confidence <= 100:
        confidence = 0
    if text == line.text:
        return replace(line, confidence=max(line.confidence, confidence/100))
    candidate = replace(line, text=text, confidence=confidence/100)
    height = line.area[3]-line.area[1]
    if not 7 <= candidate.pitch <= min(800, 3.5*height):
        return line
    if (text.count('□') > line.text.count('□') and len(text) <= len(line.text)
            or len(text) < len(line.text) and ('□' in line.text or confidence < line.confidence*100)):
        return line
    if confidence < 75 and len(text) <= len(line.text) and '□' not in line.text:
        return line
    return candidate


def zoom(page, session, lines, indices, chosen, suspect):
    """Let the reader see actual cut errors and change both the transcription and splits."""
    stage = '疑难行再放大' if suspect else '放大原行核对切线'
    updated = set()
    for start in range(0, len(indices), BATCH):
        session.cancel()
        if session.stop:
            break
        ids = indices[start:start+BATCH]
        strips = [(n, guide(page, lines[n], chosen.get(n)), suspect.get(n, set())) for n in ids]
        image = contact(strips)
        rows = session.query(f'{stage} {start+1}–{start+len(ids)}/{len(indices)}', ZOOM, image, 3500)
        replies = {r['id']-1: r for r in rows if isinstance(r, dict) and type(r.get('id')) is int}
        for n, (_, raw, old_cuts), _ in strips:
            if n not in replies:
                continue
            item = replies[n]
            original = lines[n]
            line = revise(original, item)
            changed = line.text != original.text
            if changed:
                chosen.pop(n, None)
            lines[n] = line
            if (item.get('cuts') and isinstance(item.get('text'), str)
                    and ''.join(item['text'].split()) == line.text):
                ink, _, default = guide(page, line)
                # A corrected character count changes pitch and therefore strip padding.
                x = line.area[0]
                offset = min(x, round(.32*line.pitch)) - min(x, round(.32*original.pitch))
                cuts = checked_cuts(item['cuts'], line, ink, default, source_width=raw.shape[1], offset=offset)
                if cuts is not None:
                    chosen[n] = cuts
                    changed |= cuts != old_cuts
            if changed:
                updated.add(n)
        if not session.stop and any(n not in replies for n in ids):
            session.warn('部分行未收到复查结果，保留已有切分')
    return updated


def faint_glyph(line, number, pos, crop):
    """Recover weak, still-visible strokes for inspection only. Never label empty paper."""
    lo, hi = np.percentile(crop, [1, 90])
    if not 6 <= hi-lo <= 70:
        return None
    gray = np.clip((crop.astype('float32')-lo)*255/(hi-lo), 0, 255).astype('uint8')
    ink = ne.clean(ne.contrast(gray, line.pitch), line.pitch)
    mid = len(ink)//2
    radius = round(.66*line.pitch)
    ink[:mid-radius] = 0
    ink[mid+radius:] = 0
    g = ne.glyph(line, number, pos, ink, crop, 0, crop.shape[1])
    if g is not None:
        g.reason = '浅笔迹增强，请对照原图'
        g.retried = True
    return g


def split(page, line, number, chosen, retry=False):
    """Try alternative local thresholds without ever dropping a slot just for being □."""
    result = {}
    variants = [(1., 1.)]
    if retry:
        variants.extend([(.62, .76), (1.32, 1.35)])
    for strength, flex in variants:
        ink, raw, start, end = ne.strip(page, line, strength)
        cuts = chosen if chosen is not None else ne.boundaries(ink, line, start, end, flex)
        for pos, c in enumerate(line.text):
            if not ne.supported(c) and c != '□':
                continue
            g = ne.glyph(line, number, pos, ink, raw, cuts[pos], cuts[pos+1])
            if g is None:
                continue
            if not ne.han(c):
                g.reason = '未识别，请右键改字' if c == '□' else '英数待核对，确认后计入英数样本'
            old = result.get(pos)
            if old is None or (not g.reason, g.quality) > (not old.reason, old.quality):
                g.retried = retry
                result[pos] = g
    if retry:
        for pos, c in enumerate(line.text):
            if (ne.supported(c) or c == '□') and pos not in result and cuts[pos+1] > cuts[pos]:
                g = faint_glyph(line, number, pos, raw[:, cuts[pos]:cuts[pos+1]])
                if g is not None:
                    result[pos] = g
    return result


def verify(session, items, stage):
    # Keep the contact sheet independent of the transcript. A guess on a single
    # unknown tile may help a person, but is insufficient to replace the placeholder.
    items = [g for g in items if ne.han(g.label) or g.label == '□']
    random.Random(155).shuffle(items)
    for start in range(0, len(items), 50):
        if session.stop:
            break
        batch = items[start:start+50]
        count = math.ceil(len(batch)/10)
        rows = session.query(f'{stage} {start+1}–{start+len(batch)}/{len(items)}，共{count}行，每行10格',
                             nv.REVIEW, nv.contact(batch), 1600)
        if len(rows) != count:
            if not session.stop:
                session.warn('单字复核行数不符，留待核对')
            continue
        for j, row in enumerate(rows):
            text = ''.join(row.split()) if isinstance(row, str) else ''
            tiles = batch[j*10:j*10+10]
            if len(text) != 10 or any(c != '□' for c in text[len(tiles):]):
                session.warn('单字复核列数不符，留待核对')
                continue
            for g, c in zip(tiles, text):
                if g.label == '□':
                    if ne.han(c):
                        g.reason = f'单字图疑似「{c}」，请核对原图并改字'
                else:
                    g.verified = c == g.label


def unresolved(lines, groups):
    pending = {}
    for n, line in enumerate(lines):
        bad = set()
        for i, c in enumerate(line.text):
            g = groups[n].get(i)
            if g is None:
                if ne.supported(c) or c == '□':
                    bad.add(i)
            elif c == '□' or ne.han(c) and (not g.verified or g.reason or g.score < 80):
                bad.add(i)
        if bad:
            pending[n] = bad
    return pending


def extract(image, ask_image, progress, cancel):
    from handwriting.capture import note_review
    session = Session(ask_image, progress, cancel)
    cancel()
    progress('精细识别 · 校正纸面和光照，保留原始灰度图')
    page = ne.prepare(image)
    layout = session.query('定位手写正文和笔迹组', nv.LAYOUT, page.preview(), 1800, 'regions')
    areas = list(ne.regions(page, {'regions':layout}))
    physical = note_review.extract(page,areas,session,fine=True)
    if physical:
        return physical
    lines, initial_count = find_lines(page, session, layout)
    chosen = {}
    edited = zoom(page, session, lines, list(range(len(lines))), chosen, {})
    groups = []
    for n, line in enumerate(lines):
        cancel()
        groups.append(split(page, line, n, chosen.get(n)))
    verify(session, (g for row in groups for g in row.values()), '隐藏原文核对单字')
    pending = unresolved(lines, groups)
    if pending:
        progress(f'复查 {len(pending)} 行中 {sum(map(len,pending.values()))} 个疑难字位')
        previous = list(lines)
        changed = zoom(page, session, lines, list(pending), chosen, pending)
        retry = {}
        for n, bad in pending.items():
            cancel()
            new = split(page, lines[n], n, chosen.get(n), retry=True)
            # Changing the number of characters shifts every downstream boundary.
            # Never merge different segmentations by position.
            if n not in changed:
                new = {pos: g for pos, g in new.items() if pos in bad}
            retry[n] = new
        verify(session, (g for row in retry.values() for g in row.values()), '回看后再次核对单字')
        def rank(g):
            return g.recommended, g.verified, not g.reason, g.quality
        def coverage(row):
            return sum(g.verified for g in row.values()), len(row)
        for n, row in retry.items():
            if n in changed:
                if row and coverage(row) >= coverage(groups[n]):
                    groups[n] = row
                    edited.add(n)
                else:
                    lines[n] = previous[n]
                continue
            for pos, g in row.items():
                old = groups[n].get(pos)
                if old is None or rank(g) > rank(old):
                    groups[n][pos] = g

    items = []
    missing = 0
    for n, line in enumerate(lines):
        cancel()
        skipped = []
        for pos, c in enumerate(line.text):
            if not ne.supported(c) and c != '□':
                continue
            g = groups[n].get(pos)
            if g is not None:
                try:
                    writing.features(g.tile)
                except ValueError:
                    g = None
            if g is None:
                skipped.append(str(pos+1))
                continue
            if not g.verified and not g.reason:
                g.reason = '单字未确认，请核对'
            items.append(g)
        if skipped:
            missing += len(skipped)
            progress(f'第 {n+1} 行未切出的位置（含标点计数） · ' + '、'.join(skipped))
    if not items:
        raise ValueError('未切出有效墨迹。' + (session.stop or '请检查原图或手动框选。'))
    writers = {g.writer for g in items}
    mixed = len(writers)>1 or 0 in writers
    unknown = sum(g.label == '□' for g in items)
    recommended = sum(g.recommended for g in items)
    report = (f'精细识别 · {session.calls} 次请求 · 首读 {initial_count} 行，复查后 {len(lines)} 行'
              f' · 调整 {len(edited)} 行 · 候选 {len(items)} 字（推荐 {recommended}，未识别 {unknown}）'
              f' · 未切出 {missing} 个已定位字位')
    if session.failures:
        report += f' · {session.failures} 处复查异常，请查看任务记录'
    if session.stop:
        report += '。' + session.stop
    if mixed:
        report += '。有多组或待定笔迹，已取消预选。'
    progress(report)
    return items, report, mixed
