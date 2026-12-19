"""Structure-based chunking with a recursive fallback + contextual headers.

1. Split the (blinded) resume into sections by their headings.
2. Section-specific units: Experience -> one chunk per job entry; others -> one chunk per section.
3. Any unit over `max_tokens` is split recursively (paragraphs -> lines -> sentences -> words),
   and every piece keeps the same contextual header.
4. A header like "[Section: Experience | Role: ICU RN | Dates: Jan 2019 - Present | Years: 5.9]"
   is prepended at embed time so each chunk makes sense on its own.
5. Hierarchical: every unit chunk also gets BULLET sub-chunks (one per line, same header).
   Bullets do the matching (sharp signal); units are the context shown to the LLM / recruiter.
   Measured on the demo set: bullet-level matching separates "has the skill" from "doesn't"
   with AUC 0.97 vs 0.67 for whole-job chunks (see README, "Why bullet sub-chunks").
"""
import re
from dataclasses import dataclass
from datetime import date

SECTION_ALIASES = {
    "summary": ["summary", "profile", "objective", "professional summary", "career summary"],
    "experience": ["experience", "work experience", "professional experience", "employment history",
                   "work history", "federal experience"],
    "skills": ["skills", "technical skills", "core competencies", "key skills", "clinical skills"],
    "education": ["education", "academic background"],
    "certifications": ["certifications", "certification", "licenses", "license", "licensure",
                       "licenses & certifications", "licenses and certifications",
                       "certifications & licenses", "certifications and licenses", "clearance",
                       "credentials"],
    "other": ["additional information", "awards", "volunteer", "publications", "languages"],
}
_HEADER_LOOKUP = {alias: sec for sec, aliases in SECTION_ALIASES.items() for alias in aliases}

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_DATE = r"(?:(?:[A-Za-z]{3,9}\.?\s+)?\d{4}|\d{1,2}/\d{4})"
DATE_RANGE = re.compile(
    rf"(?P<start>{_DATE})\s*(?:-|–|—|to)\s*(?P<end>{_DATE}|present|current|now)", re.I)


@dataclass
class Chunk:
    section: str
    text: str
    header: str
    role_title: str | None = None
    years: float | None = None
    start: date | None = None
    end: date | None = None
    granularity: str = "unit"          # unit | bullet
    parent_index: int | None = None    # for bullets: index of the unit chunk they came from

    @property
    def embed_text(self) -> str:
        return f"{self.header}\n{self.text}"


def approx_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3) + 1


def parse_date(s: str, today: date | None = None) -> date | None:
    today = today or date.today()
    s = s.strip().lower().rstrip(".")
    if s in ("present", "current", "now"):
        return today
    m = re.match(r"(\d{1,2})/(\d{4})", s)
    if m:
        return date(int(m.group(2)), max(1, min(12, int(m.group(1)))), 1)
    m = re.match(r"([a-z]{3,9})\.?\s+(\d{4})", s)
    if m and m.group(1)[:3] in MONTHS:
        return date(int(m.group(2)), MONTHS[m.group(1)[:3]], 1)
    m = re.match(r"(\d{4})", s)
    if m:
        return date(int(m.group(1)), 1, 1)
    return None


def years_between(a: date, b: date) -> float:
    return max(0.0, round(((b.year - a.year) * 12 + (b.month - a.month)) / 12, 1))


def _header_of(line: str) -> str | None:
    key = line.strip().strip(":").strip().lower()
    return _HEADER_LOOKUP.get(key) if len(key) < 45 else None


def split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("summary", [])]
    for ln in text.splitlines():
        sec = _header_of(ln)
        if sec and sec != sections[-1][0]:
            sections.append((sec, []))
        elif sec:
            continue  # same section repeated (e.g. preamble + SUMMARY) -> merge
        else:
            sections[-1][1].append(ln)
    return [(s, "\n".join(lines).strip()) for s, lines in sections if "\n".join(lines).strip()]


def _is_bullet(line: str) -> bool:
    return line.lstrip().startswith(("-", "•", "*", "·"))


def split_jobs(body: str) -> list[str]:
    """A new job entry starts at a non-bullet line that contains a date range."""
    entries: list[list[str]] = []
    for ln in body.splitlines():
        if DATE_RANGE.search(ln) and not _is_bullet(ln):
            # title may sit on the line just before the date line ("ICU RN\nJan 2019 - Present")
            if entries and entries[-1] and not _is_bullet(entries[-1][-1]) \
                    and not DATE_RANGE.search(entries[-1][-1]) and len(entries[-1]) > 1:
                prev = entries[-1].pop()
                entries.append([prev, ln])
            else:
                entries.append([ln])
        elif entries:
            entries[-1].append(ln)
        else:
            entries.append([ln])
    return ["\n".join(e).strip() for e in entries if "\n".join(e).strip()]


def _job_meta(entry: str, today: date | None = None):
    m = DATE_RANGE.search(entry)
    if not m:
        return None, None, None, None
    start, end = parse_date(m.group("start"), today), parse_date(m.group("end"), today)
    first = entry.splitlines()[0]
    title_src = first if DATE_RANGE.search(first) is None else first[: DATE_RANGE.search(first).start()]
    if not title_src.strip(" |,-–—"):
        title_src = first
    title = re.split(r"\s*[|,–—]\s*|\s+-\s+", title_src.strip(" |,-–—"))[0].strip() or None
    yrs = years_between(start, end) if start and end else None
    return title, start, end, yrs


def recursive_split(text: str, max_tokens: int) -> list[str]:
    """Split by the largest natural separator that brings pieces under the limit."""
    if approx_tokens(text) <= max_tokens:
        return [text]
    for sep in ("\n\n", "\n", ". ", " "):
        parts = [p for p in text.split(sep) if p.strip()]
        if len(parts) < 2:
            continue
        out, buf = [], ""
        for p in parts:
            cand = f"{buf}{sep}{p}" if buf else p
            if approx_tokens(cand) <= max_tokens:
                buf = cand
            else:
                if buf:
                    out.append(buf)
                buf = p
        if buf:
            out.append(buf)
        result = []
        for piece in out:
            result.extend(recursive_split(piece, max_tokens) if approx_tokens(piece) > max_tokens else [piece])
        return result
    return [text]


MIN_BULLET_CHARS = 15


def add_bullets(units: list[Chunk]) -> list[Chunk]:
    out = list(units)
    for i, u in enumerate(units):
        for line in u.text.splitlines():
            t = line.strip().lstrip("-•*· ").strip()
            if len(t) >= MIN_BULLET_CHARS and "[CANDIDATE]" not in t:
                out.append(Chunk(u.section, t, u.header, u.role_title, u.years, u.start, u.end, "bullet", i))
    return out


def chunk_resume(blinded: str, max_tokens: int = 400, today: date | None = None) -> list[Chunk]:
    """Unit chunks followed by their bullet sub-chunks."""
    return add_bullets(chunk_units(blinded, max_tokens, today))


def chunk_units(blinded: str, max_tokens: int = 400, today: date | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, body in split_sections(blinded):
        if section == "experience":
            for entry in split_jobs(body):
                title, start, end, yrs = _job_meta(entry, today)
                dates = DATE_RANGE.search(entry)
                header = "[Section: Experience"
                if title:
                    header += f" | Role: {title}"
                if dates:
                    header += f" | Dates: {dates.group(0)}"
                if yrs is not None:
                    header += f" | Years: {yrs}"
                header += "]"
                for piece in recursive_split(entry, max_tokens):
                    chunks.append(Chunk("experience", piece, header, title, yrs, start, end))
        else:
            header = f"[Section: {section.title()}]"
            for piece in recursive_split(body, max_tokens):
                chunks.append(Chunk(section, piece, header))
    return chunks


def total_experience_years(chunks: list[Chunk]) -> float:
    """Union of job date ranges (overlapping jobs are not double counted)."""
    spans = sorted({(c.start, c.end) for c in chunks if c.start and c.end})
    total, cur_s, cur_e = 0.0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += years_between(cur_s, cur_e)
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += years_between(cur_s, cur_e)
    return round(total, 1)
