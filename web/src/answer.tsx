import type { ReactNode } from "react";

// the [Document Name, Page X] citations the synthesizer prompt asks for (CITATION_RE in src/agent.py)
const CITATION = /\[([^\]]+?),\s*Page\s*(\d+)\]/gi;
const INLINE = /(\[[^\]]+?,\s*Page\s*\d+\]|\*\*[^*]+\*\*|`[^`]+`)/gi;
// is_refusal in src/agent.py looks for this marker
const REFUSAL_MARKER = "information unavailable in provided documents";

export interface Citation {
  document: string;
  page: number;
}

export function citations(answer: string): Citation[] {
  const seen = new Map<string, Citation>();
  for (const match of answer.matchAll(CITATION)) {
    const citation = { document: match[1].trim(), page: Number(match[2]) };
    seen.set(`${citation.document}#${citation.page}`, citation);
  }
  return [...seen.values()];
}

export function isRefusal(answer: string): boolean {
  return answer.toLowerCase().split(/\s+/).join(" ").includes(REFUSAL_MARKER);
}

function inline(text: string, key: string): ReactNode[] {
  return text.split(INLINE).filter(Boolean).map((part, i) => {
    const k = `${key}-${i}`;
    const cite = /^\[([^\]]+?),\s*Page\s*(\d+)\]$/i.exec(part);
    if (cite) return <span key={k} className="cite">{cite[1].trim()}, p. {cite[2]}</span>;
    if (part.startsWith("**") && part.endsWith("**")) return <strong key={k}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("`") && part.endsWith("`")) return <code key={k}>{part.slice(1, -1)}</code>;
    return part;
  });
}

type Block =
  | { kind: "heading"; text: string }
  | { kind: "paragraph"; lines: string[] }
  | { kind: "list"; ordered: boolean; items: string[][] };

// The model writes light markdown: headings, numbered and bulleted lists, bold and code. This handles just that,
// and never renders HTML from the answer.
export function parseBlocks(answer: string): Block[] {
  const blocks: Block[] = [];
  for (const raw of answer.split(/\r?\n/)) {
    const line = raw.trimEnd();
    const last = blocks[blocks.length - 1];
    if (!line.trim()) {
      if (last?.kind === "paragraph") blocks.push({ kind: "paragraph", lines: [] });
      continue;
    }
    const heading = /^#{1,6}\s+(.*)$/.exec(line.trim());
    const ordered = /^\d+[.)]\s+(.*)$/.exec(line.trim());
    const bullet = /^[-*]\s+(.*)$/.exec(line.trim());
    const indented = /^\s{2,}/.test(raw);
    if (heading) {
      blocks.push({ kind: "heading", text: heading[1] });
    } else if (ordered || bullet) {
      const isOrdered = Boolean(ordered);
      const text = (ordered ?? bullet)![1];
      if (indented && bullet && last?.kind === "list") {
        last.items[last.items.length - 1].push(`• ${text}`);
      } else if (last?.kind === "list" && last.ordered === isOrdered) {
        last.items.push([text]);
      } else {
        blocks.push({ kind: "list", ordered: isOrdered, items: [[text]] });
      }
    } else if (indented && last?.kind === "list") {
      last.items[last.items.length - 1].push(line.trim());
    } else if (last?.kind === "paragraph") {
      last.lines.push(line.trim());
    } else {
      blocks.push({ kind: "paragraph", lines: [line.trim()] });
    }
  }
  return blocks.filter((b) => b.kind !== "paragraph" || b.lines.length > 0);
}

export function Answer({ text }: { text: string }) {
  return (
    <div className="answer">
      {parseBlocks(text).map((block, i) => {
        const key = `b${i}`;
        if (block.kind === "heading") return <h3 key={key}>{inline(block.text, key)}</h3>;
        if (block.kind === "paragraph") {
          return (
            <p key={key}>
              {block.lines.flatMap((line, j) => (j === 0 ? inline(line, `${key}-${j}`) : [<br key={`${key}-br${j}`} />, ...inline(line, `${key}-${j}`)]))}
            </p>
          );
        }
        const items = block.items.map((lines, j) => (
          <li key={`${key}-${j}`}>
            {lines.flatMap((line, n) => (n === 0 ? inline(line, `${key}-${j}-${n}`) : [<br key={`${key}-${j}-br${n}`} />, ...inline(line, `${key}-${j}-${n}`)]))}
          </li>
        ));
        return block.ordered ? <ol key={key}>{items}</ol> : <ul key={key}>{items}</ul>;
      })}
    </div>
  );
}
