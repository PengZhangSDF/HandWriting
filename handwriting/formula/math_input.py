# SPDX-License-Identifier: AGPL-3.0-only
"""Find inline and display math without changing the user's text.

Recognition is local and does not load any weights. Actual typesetting remains
with the bounded MathWriting parser, which never executes TeX commands.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import re


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    expr: str
    automatic: bool = False
    display: bool = False


@dataclass(frozen=True, slots=True)
class Reading:
    source: str
    spans: tuple[Span, ...]

    def plain(self):
        """Keep the original indices of the surrounding text and its styles."""
        body = list(self.source)
        for item in self.spans:
            body[item.start:item.end] = ' ' * (item.end-item.start)
        return ''.join(body)

    def layout(self):
        # Each formula is an indivisible cell. Flatten only its internal breaks.
        cells = list(self.source)
        for item in self.spans:
            cells[item.start] = '$'
            for i in range(item.start+1,item.end):
                if cells[i] in '\n\r':
                    cells[i] = ' '
        return ''.join(cells)


# Explicit delimiters, code and addresses take priority over inferred math.
_ENV = re.compile(r'\\begin\{(?P<env>aligned|gathered|[pbvBV]?matrix|cases|(?:equation|align|gather)\*?)\}')
_ASSIGN = re.compile(r'(?<![a-zA-Z0-9_])[a-zA-Z](?:\([a-zA-Z, ]+\))?[ \t]*=[ \t]*$')
_MARKER = re.compile(
    r'(?P<fence>^[ \t]{0,3}(?P<ticks>\x60{3,}|~{3,})[ \t]*(?P<lang>[^\r\n]*))'
    r'|(?P<code>\x60+)'
    r'|'+_ENV.pattern+
    r'|(?P<address>(?i:https?://|ftp://|www\.|[a-z]:[\\/]|\\\\(?=[A-Za-z])|\.{1,2}[\\/])'
    r'[^\s，。；！？、\u3400-\u9fff]+|(?<![a-zA-Z0-9_.+-])[a-zA-Z0-9_.+-]+@[\w.-]+\.[a-zA-Z]{2,})'
    r'|(?P<delimiter>(?<!\\)\${1,2}(?!\$)|(?<!\\)\\[\[(])', re.M)
_SINGLE_END = re.compile(r'(?<![\\$])\$(?!\$)|(?<![\\$\s])\$(?=\${1,2}(?!\$))')
_CLOSER = {'$':'$', '$$':'$$', r'\(':r'\)', r'\[':r'\]'}
_LINE_END = re.compile(r'[ \t]*\\{1,2}[ \t]*(?=\r?$)',re.M)
_BREAK_LINE = re.compile(r'\r?\n[ \t]*\\{1,2}[ \t]*(?=\r?$)',re.M)
_EXTRA_BREAK = re.compile(r'\\{1,2}\s*$')
_BULLET = re.compile(r'(?:[0-9]{1,4}[.)]|[-*])[ \t]+')
_FILENAME = re.compile(r'\.[A-Za-z]{2,5}(?:\s|$)')
_DIST = re.compile(r'(?<=[a-zA-Z)])\s*~\s*(?=[a-zA-Z])')

# A comma may be a separator inside U(a,b). Chinese punctuation and prose
# stay outside the equation. Deliberately avoid dates, ranges and lone digits.
_RUN = re.compile(
    r"[a-zA-Z0-9 \t\\{}()[\]^_+*/=<>|!'.,%&~\-\u0370-\u03ff"
    r"⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ₀-₉₊₋₌₍₎ₐ-ₜℕℤℚℝℂℙ"
    r"−×÷±∓≤≥≠≈∞∑∏∫∬∮∂∇→⇒↔∈∉⊂⊆∪∩∀∃·√∛∜′∼≡∝⊥∅∠°"
    r"Ａ-Ｚａ-ｚ０-９＝＋－（）＜＞／\U0001d400-\U0001d7ff]+")
_WORD = re.compile(r'\\[a-zA-Z]+|\\.|[{}]|[a-zA-Z]{2,}')
_FUNCTIONS = set(('sin cos tan cot sec csc arcsin arccos arctan log ln exp lim max min '
                  'sup inf det gcd dim mod sinh cosh tanh arg rank Var Cov Pr dx dy dz dt du dv').split())
_HINT = re.compile(r'[=＝<>＜＞≈≡∝≤≥≠∼∈∉⊂⊆∪∩∑∏∫∬∮√∛∜∞±∓×÷→⇒↔∂∇]|'
                   r'[A-Za-z0-9)}\]α-ωΑ-Ω][ \t]*(?:\^|[⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ₀-₉])|'
                   r'(?<![A-Za-z0-9])[A-Za-zα-ωΑ-Ω]_(?:\{|[0-9a-zA-Z](?![a-zA-Z]))|'
                   r'(?<=[a-zA-Z0-9)\]}α-ω])[ \t]*[+*＋][ \t]*(?=[a-zA-Z0-9(α-ω])|'
                   r'(?<![A-Za-z])(?:sin|cos|tan|ln|log|lim|exp)\s*\(')
_COMMAND = re.compile(
    r'\\(?:[dt]?frac|sqrt|sum|prod|int|iint|oint|lim|sin|cos|tan|log|ln|binom|'
    r'partial|nabla|infty|pm|mp|cdot|times|div|leq?|geq?|neq?|sim|approx|equiv|'
    r'in|notin|subset|subseteq|supset|supseteq|cup|cap|to|rightarrow|Rightarrow|forall|exists|'
    r'mathbb|vec|hat|bar|overline|dot|ddot|alpha|beta|gamma|delta|epsilon|varepsilon|'
    r'zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|omicron|rho|sigma|tau|upsilon|pi|phi|'
    r'varphi|vartheta|varpi|varsigma|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|'
    r'Upsilon|Phi|Psi|Omega)(?![A-Za-z])')


def _display(body):
    """Keep matrix separators and intentional equation rows in a display."""
    body = body.strip()
    env = _ENV.match(body)
    if env and env['env'].rstrip('*') in ('equation','align','gather'):
        name = env['env']
        end = r'\end{'+name+'}'
        if body.endswith(end):
            body = body[env.end():-len(end)].strip()
            if name.rstrip('*')!='equation':
                target = 'aligned' if name.startswith('align') else 'gathered'
                body = r'\begin{'+target+'}'+body+r'\end{'+target+'}'
    if _ENV.search(body):
        return ' '.join(body.splitlines())
    if r'\\' in body:
        return r'\begin{aligned}' + body + r'\end{aligned}'
    rows = [line.strip() for line in body.splitlines() if line.strip()]
    if len(rows)>1 and all(re.search(r'[=≤≥<>]',line) for line in rows):
        return r'\begin{gathered}' + r'\\'.join(rows) + r'\end{gathered}'
    return ' '.join(rows)


def _parts(run):
    """Avoid absorbing English words around 'if x=1 then y=2'."""
    start = depth = 0
    for word in _WORD.finditer(run):
        val = word[0]
        if val=='{':
            depth += 1
            continue
        if val=='}':
            depth = max(0,depth-1)
            continue
        if depth or val.startswith('\\') or val in _FUNCTIONS:
            continue
        # Adjacent variables are common in b²-4ac, E=mc² and fractions.
        if len(val)==2 and val.islower() and val not in ('if','or','is','at','in','to','of','by','on','as','an','it','we'):
            continue
        yield start,word.start()
        start = word.end()
    yield start,len(run)


def _bare(text,lo,hi):
    for run in _RUN.finditer(text,lo,hi):
        raw = run[0]
        if not (_HINT.search(raw) or _COMMAND.search(raw) or _DIST.search(raw)):
            continue
        for a,b in _parts(raw):
            piece = raw[a:b]
            left = len(piece)-len(piece.lstrip(' \t,.'))
            if bullet := _BULLET.match(piece,left):
                left = bullet.end()
            expr = piece[left:].rstrip(' \t,.')
            expr = _EXTRA_BREAK.sub('',expr).rstrip()
            if not expr or not (_HINT.search(expr) or _COMMAND.search(expr) or _DIST.search(expr)):
                continue
            if (expr[0] in '=<>^_*/&' or expr[-1] in '=<>^_+*/-&' or
                    any(t in expr for t in ('==','=>','!=','++','**','__','//','&&','||'))):
                continue
            if not any(c.isalnum() for c in expr) or _FILENAME.search(expr):
                continue
            if any(expr.count(l)!=expr.count(r) for l,r in [('(',')'),('{','}'),('[',']')]):
                continue
            start = run.start()+a+left
            if start>lo and text[start-1] in '/\\@_':
                continue
            end = start+len(expr)
            if text[end:end+1]=='.' and _FILENAME.match(text,end):
                continue
            if re.search(r'\d{7,}',expr) and '=' not in expr and '\\' not in expr:
                continue
            yield Span(start,end,_DIST.sub('∼',expr),True)


def _marked(text):
    """Yield explicit math and protected regions. None means literal text."""
    pos = 0
    while match := _MARKER.search(text,pos):
        previous = pos
        start,pos = match.span()
        if match['env']:
            closer = r'\end{'+match['env']+'}'
            close = text.find(closer,pos)
            if close>=0:
                pos = close+len(closer)
                prefix = _ASSIGN.search(text,max(previous,start-80),start)
                if prefix:
                    start = prefix.start()
                yield start,pos,_display(text[start:pos])
            continue
        if match['address']:
            yield start,pos,None
            continue
        if match['fence']:
            ticks = match['ticks']
            closing = re.compile(r'^[ \t]{0,3}'+re.escape(ticks[0])+'{'+str(len(ticks))+r',}[ \t]*\r?$',re.M)
            end = closing.search(text,pos)
            if not end:
                yield start,len(text),None
                return
            body = text[pos:end.start()]
            pos = end.end()
            marked = match['lang'].strip().lower() in ('math','latex','tex')
            yield start,pos,_display(body) if marked else None
            continue
        if match['code']:
            close = text.find(match['code'],pos)
            if close>=0:
                pos = close+len(match['code'])
                yield start,pos,None
            continue
        delimiter = match['delimiter']
        # A previous formula may have just consumed the first one or two
        # dollars in a sequence, as in "$a$$$b$$" or "$$b$$$c$".
        if delimiter.startswith('$') and start>previous and text[start-1]=='$':
            continue
        closer = _CLOSER[delimiter]
        if delimiter=='$':
            end = _SINGLE_END.search(text,pos)
            if not end:
                continue
            stop = end.start()
            if '\n' in text[pos:stop]:
                continue
            # Do not join two prices into a single formula.
            body = text[pos:stop]
            if (text[pos:pos+1].isdigit() and (text[stop+1:stop+2].isdigit() or
                    re.search(r'[\u3400-\u9fff]',body) or body.endswith((' ', '\t')) and
                    text[stop+1:stop+2].isalnum())):
                continue
            if re.match(r'[A-Z_][A-Z0-9_]*\s+',body) and text[stop+1:stop+2].isupper():
                continue
        else:
            stop = text.find(closer,pos)
            if stop<0:
                continue
        body = text[pos:stop]
        pos = stop+len(closer)
        yield start,pos,_display(body) if delimiter in ('$$',r'\[') else body.strip()


def read(text,automatic=True):
    """Return ordered, non-overlapping spans with offsets in the original text."""
    items = []
    pos = 0
    for start,end,expr in _marked(text):
        if automatic:
            items.extend(_bare(text,pos,start))
        if expr is not None:
            display = text[start:end].lstrip().startswith(('$$',r'\[','\x60'*3,'~~~',
                                                           r'\begin{align',r'\begin{gather',r'\begin{equation'))
            items.append(Span(start,end,expr,display=display))
        pos = end
    if automatic:
        items.extend(_bare(text,pos,len(text)))
    # Chat pastes can include Markdown hard breaks and slash-only lines.
    # Suppress these only after detected math, never elsewhere in the source.
    for i,item in enumerate(items):
        end = item.end
        if suffix := _LINE_END.match(text,end):
            end = suffix.end()
        while marker := _BREAK_LINE.match(text,end):
            end = marker.end()
        if end!=item.end:
            items[i] = replace(item,end=end)
    return Reading(text,tuple(items))


# Pass a preview's recognition result to the rendering worker. The plain-text
# pass is explicitly marked as such to avoid detecting part of it twice.
_current = ContextVar('formula_input',default=None)


@contextmanager
def use(reading):
    token = _current.set(reading)
    try:
        yield
    finally:
        _current.reset(token)


def current(text):
    value = _current.get()
    if value is not None and value.source==text:
        return value
    return read(text)
