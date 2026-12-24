# SPDX-License-Identifier: AGPL-3.0-only
"""OpenAI-compatible vision client. Windows protects saved keys for the current login."""
import base64
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass, asdict, field
import io
import json
import os
from pathlib import Path
import random
import time
from urllib import request, error, parse
from PIL import Image, ImageDraw

SETTINGS = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'PaperInkStudio' / 'handwriting-ai.json'
DEEPSEEK = 'https://api.deepseek.com'
FLASH = 'deepseek-flash'
CONTEXT = 1_000_000


def environment_key():
    return os.environ.get('DEEPSEEK_API','').strip()


class Blob(ct.Structure):
    _fields_ = [('size', wt.DWORD), ('data', ct.c_void_p)]


def protect(data, decrypt=False):
    if not data:
        return b''
    raw = ct.create_string_buffer(data)
    src, dst = Blob(len(data), ct.addressof(raw)), Blob()
    library = ct.windll.crypt32
    fn = library.CryptUnprotectData if decrypt else library.CryptProtectData
    if not fn(ct.byref(src), None, None, None, None, 1, ct.byref(dst)):
        raise ValueError('Windows 无法读取或保护密钥，请重新填写')
    try:
        return ct.string_at(dst.data, dst.size)
    finally:
        ct.windll.kernel32.LocalFree(ct.c_void_p(dst.data))


@dataclass(frozen=True)
class Config:
    endpoint: str = ''
    model: str = ''
    context: int = 32768
    key: str = field(default='', repr=False)
    vision: bool = False
    assist: bool = False

    @property
    def official(self):
        return self.model == FLASH and self.endpoint.rstrip('/') in (
            DEEPSEEK, DEEPSEEK+'/v1', DEEPSEEK+'/chat/completions', DEEPSEEK+'/v1/chat/completions')

    def api_key(self):
        # Never copy the environment value to the UI, settings or a custom endpoint.
        return self.key or (environment_key() if self.official else '')

    def url(self):
        parts = parse.urlsplit(self.endpoint)
        if not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError('请输入不含密钥、查询参数的服务地址')
        if parts.scheme != 'https' and not (parts.scheme == 'http' and parts.hostname in ('localhost','127.0.0.1','::1')):
            raise ValueError('远程端点必须使用 HTTPS')
        url = self.endpoint.rstrip('/')
        if url.endswith('/chat/completions'):
            return url
        return url + ('/v1' if not parts.path.strip('/') else '') + '/chat/completions'

    def save(self):
        self.url()
        if not self.model.strip() or not 4096 <= self.context <= 4000000:
            raise ValueError('请检查模型名称和上下文窗口')
        obj = asdict(self)
        obj.pop('key')
        # Bind the key to its configured destination, even if the JSON is edited.
        raw = json.dumps([self.endpoint, self.key]).encode() if self.key else b''
        obj['protected'] = base64.b64encode(protect(raw)).decode()
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        tmp = SETTINGS.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), 'utf8')
        tmp.replace(SETTINGS)

    @classmethod
    def load(cls):
        if not SETTINGS.exists():
            return cls()
        obj = json.loads(SETTINGS.read_text('utf8'))
        blob = obj.pop('protected')
        if blob:
            endpoint, key = json.loads(protect(base64.b64decode(blob), True))
            if endpoint != obj['endpoint']:
                raise ValueError('服务地址已变更，请重新输入密钥')
            obj['key'] = key
        return cls(**obj)


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def image_url(im, edge=1536):
    image = im.convert('RGB')
    image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, 'JPEG', quality=92)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def message(prompt, images=(), *, edge=1536):
    if not images:
        return {'role':'user','content':prompt}
    content = [{'type':'text','text':prompt}]
    for im in images:
        content.append({'type':'image_url','image_url':{'url':image_url(im,edge)}})
    return {'role':'user','content':content}


def json_answer(text):
    try:
        if not isinstance(text,str):
            raise ValueError
        start = text.index('{')
        result, end = json.JSONDecoder().raw_decode(text[start:])
        if (not isinstance(result,dict) or text[:start].rstrip().endswith('[')
                or text[start+end:].lstrip().startswith(('{',',',']'))):
            raise ValueError
        return result
    except (ValueError, TypeError, RecursionError):
        raise ValueError('AI 未按约定返回 JSON，请重试或更换支持指令的视觉模型') from None


def ask(config, messages, limit=4096):
    url = config.url()
    key = config.api_key()
    if not key:
        raise ValueError('请设置 DEEPSEEK_API 或在 AI 设置中填写 API Key 并验证视觉能力')
    if not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError('密钥格式异常，请检查空格和换行')
    # Reserve room for output. UTF-8 bytes overestimate typical text token counts.
    size = 0
    for msg in messages:
        content = msg['content']
        size += len(content.encode()) if isinstance(content,str) else sum(
            len(c['text'].encode()) if c['type']=='text' else 4096 for c in content)
    if size + limit + len(messages)*16 > config.context:
        raise ValueError('本轮输入超出上下文预算，请减少附件、页数或清空对话')
    payload = dict(model=config.model, messages=messages, max_tokens=limit, stream=False)
    if config.official:
        # The default reasoning mode can consume the entire OCR output budget.
        payload.update(thinking={'type':'disabled'}, temperature=0)
        if any(m.get('role')=='system' and 'JSON' in m['content'] for m in messages):
            payload['response_format']={'type':'json_object'}
    req = request.Request(url, json.dumps(payload, ensure_ascii=False).encode(),
        {'Authorization':'Bearer '+key, 'Content-Type':'application/json','User-Agent':'PaperInkStudio/1.1'})
    for attempt in range(3):
        try:
            with request.build_opener(NoRedirect()).open(req, timeout=100) as response:
                data = json.loads(response.read(8000000))
            break
        except error.HTTPError as exc:
            exc.close()
            if config.official and attempt < 2 and exc.code in (429, 500, 502, 503, 504):
                time.sleep(1 << attempt)
                continue
            hint = {401:'密钥无效或已过期',402:'请检查账户余额',403:'无权调用此模型',404:'请检查端点和模型名称',
                    429:'请求过快',400:'请确认模型支持 Chat Completions 和图片输入',
                    413:'请求过大，请减少图片'}.get(exc.code, '请检查网络与服务配置')
            raise ValueError(f'AI 服务 HTTP {exc.code}，{hint}') from None
        except (OSError, ValueError):
            raise ValueError('无法获取 AI 响应，请检查网络、超时或接口格式') from None
    if isinstance(data,dict) and data.get('choices') and isinstance(data['choices'],list):
        if isinstance(data['choices'][0],dict) and data['choices'][0].get('finish_reason')=='length':
            raise ValueError('模型输出已截断，请拆分页面或缩短单次任务')
    try:
        text = data['choices'][0]['message']['content'].strip()
        if not text:
            raise ValueError
        return text.replace(key, '***')
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        raise ValueError('AI 返回空内容，请确认模型支持多模态聊天并有足够输出空间') from None


def vision_test(config):
    code = str(random.SystemRandom().randint(10000,99999))
    img = Image.new('RGB',(480,180),'#f9faf7')
    ImageDraw.Draw(img).text((240,90),code, fill='#16274a',font_size=104,anchor='mm')
    answer = ask(config,[message('只输出图里的五位数字，不要解释。',[img])],1024)
    if code not in answer:
        raise ValueError('未能识别随机测试图，请使用能看图的模型')
    return '视觉验证通过，已正确识别随机测试图'
